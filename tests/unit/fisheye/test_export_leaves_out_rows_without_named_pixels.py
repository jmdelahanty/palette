"""Merged training exports leave out the rows whose crop pixels have no named format.

Maintainer decision 2026-12-24 (``docs/training_data_workflow.md``, "unnamed
rows stay out of merged training exports"): in a crop run that names its rows
one by one, a row that is not named (a full-frame fallback row, or a
crop-video row whose own evidence contradicts its code) is not exported, with
whatever label was written on it. The rule is
``crop_consumer.crop_run_rows_excluded_for_unnamed_pixels``; a crop run with
no named row excludes nothing.

Everything here goes through the real exporters, the real check command
(``fisheye.utils.check_training_export_source_digests``) and crop runs with
fallback rows made by the fixtures of the pixel-naming tests.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import zarr

from fisheye.shared import subject_mask_seed_validity as sv
from fisheye.shared import training_export_source_digest as sd
from fisheye.shared.training_selection_digest import EXPORT_SOURCE_DIGESTS_KEY
from fisheye.shared.training_zarr_helpers import ROWS_LEFT_OUT_FOR_UNNAMED_PIXELS_KEY
from fisheye.shared.zarr.crop_consumer import (
    CROP_ROWS_EXCLUDED_FOR_UNNAMED_PIXELS_RULE,
    CropRunDeclaredStateRefusal,
    crop_run_can_be_named_by_row,
    crop_run_rows_excluded_for_unnamed_pixels,
)
from fisheye.utils import check_training_export_source_digests as check
from fisheye.utils import export_keypoint_training_zarr as keypoint_export
from fisheye.utils import export_subject_mask_training_zarr as mask_export
from tests.unit.fisheye import _promptable_seed_fixtures as fx
from tests.unit.fisheye.test_crop_run_rows_excluded_for_unnamed_pixels import (
    CROP_VIDEO_CONTRACT_REFUSAL,
    OTHER_SCHEMA_MANIFEST_REFUSAL,
    crop_video_run_with_a_contract_of_another_shape_attrs,
    run_manifest_of_another_schema,
)
from tests.unit.fisheye.test_export_keypoint_training_zarr import THREE_POINT_SKELETON, _write_source_pose_zarr
from tests.unit.fisheye.test_export_subject_mask_seed_validity import _approve_all, _editable
from tests.unit.fisheye.test_export_subject_mask_training_zarr import (
    _write_refined_subject_source,
    _write_source_subject_zarr,
)
from tests.unit.fisheye.test_row_validity_excludes_unnamed_crop_rows import _draw, _hybrid_seeded, _make_v3
from tests.unit.fisheye.test_subject_mask_marked_absent import _unseeded_editable
from tests.unit.fisheye.test_subject_mask_seed_row_naming import NAMED, ROWS, UNNAMED, _hybrid_store, _sealed, _seed
from tests.unit.fisheye.training_acquisition_crop_store_fixture import build_acquisition_crop_training_store

CROP = f"crop_runs/{fx.CROP_RUN}"
RUN = "refined_seed_001"
REFINED = f"refined_subject_masks_runs/{RUN}"
FALLBACK = fx.FALLBACK_ROW_REASON
# The arrays of a merged mask export with one entry per exported row.
MASK_ROW_ARRAYS = (
    "crop_runs/export_run/roi_images", "crop_runs/export_run/bbox_norm_coords",
    "crop_runs/export_run/crop_bbox_norm_coords", "crop_runs/export_run/frame_indices",
    "crop_runs/export_run/detection_source", "subject_mask_runs/export_run/masks_roi",
    "subject_mask_runs/export_run/target_valid_channels", "source_index/source_dataset_idx",
    "source_index/source_frame_idx", "source_index/source_roi_idx", "source_index/source_refined_row_ids",
    "source_index/source_detect_row_index", "source_index/label_origin_codes",
    "source_index/supervision_mode_codes",
)


def _open(path: Path, mode: str = "r") -> zarr.Group:
    return zarr.open_group(str(path), mode=mode, use_consolidated=False)


def _distinct_rows(store: Path) -> None:
    """Give every crop row its own pixels and box, so a wrong row shows."""

    crop = _open(store, "r+")[CROP]
    rng = np.random.default_rng(7)
    crop["roi_images"][:] = rng.integers(0, 255, size=crop["roi_images"].shape, dtype=np.uint8)
    crop["bbox_norm_coords"][:] = rng.uniform(0.1, 0.9, size=crop["bbox_norm_coords"].shape).astype(np.float32)


def _reviewed_hybrid(tmp_path: Path, *, unnamed=UNNAMED) -> Path:
    """An approved editable run made from a v4 seed, on a hybrid crop run whose rows ``unnamed`` are fallback rows."""

    if list(unnamed) == UNNAMED:
        store = _hybrid_seeded(tmp_path)
    else:
        store = _hybrid_store(tmp_path / "rec_training.zarr", unnamed=unnamed)
        _seed(store, tmp_path, **_sealed(unnamed=unnamed))
        root = _open(store, "r+")
        root.attrs.update({"dataset_id": "rec_seed", "session_uuid": "rec_seed"})
        if "bbox_norm_coords" not in root[CROP]:
            root[CROP].create_array("bbox_norm_coords", data=np.zeros((ROWS, 4), dtype=np.float32))
    _distinct_rows(store)
    _editable(store)
    _approve_all(store)
    return store


def _mask_export(store: Path, out: Path, *, run: str = RUN, **options) -> Path:
    mask_export.export_merged_subject_mask_training_zarr(
        store, out, run_name="export_run", overwrite=True, source_stage_group="refined_subject_masks_runs",
        subject_run=run, subject_label_schema="subject_v1_lr", **options)
    assert mask_export.validate_merged_subject_mask_training_zarr(out, expected_label_schema_id="subject_v1_lr")
    return out


def _arrays(group: zarr.Group, prefix: str = "") -> list[tuple[str, zarr.Array]]:
    """Every array under ``group``, by path."""

    found = [(f"{prefix}{name}", group[name]) for name in sorted(group.array_keys())]
    for name in sorted(group.group_keys()):
        found.extend(_arrays(group[name], f"{prefix}{name}/"))
    return found


def _training_export(out: Path) -> dict:
    return dict(_open(out).attrs["training_export"])


def _statuses(out: Path) -> list[str]:
    return [source["status"] for source in check.check_training_export_source_digests(out)["sources"]]


# --- the mask export -------------------------------------------------------------------


def test_a_mask_drawn_on_a_fallback_row_after_approval_is_not_exported(tmp_path: Path) -> None:
    store = _reviewed_hybrid(tmp_path)
    drawn = _draw(store, UNNAMED[0])  # written after the part was approved
    source = _open(store)
    assert bool(source[f"{REFINED}/edit_applied"][UNNAMED[0], 0])
    assert int(np.asarray(source[f"{REFINED}/masks_roi"][UNNAMED[0], 0]).sum()) == int(drawn.sum()) > 0

    out = _mask_export(store, tmp_path / "out.zarr")
    export = _open(out)
    # Every per-row array holds the named rows only, in stored order.
    for name in MASK_ROW_ARRAYS:
        assert int(export[name].shape[0]) == len(NAMED), name
    assert np.asarray(export["source_index/source_roi_idx"][:]).tolist() == NAMED
    assert np.asarray(export["source_index/source_dataset_idx"][:]).tolist() == [0] * len(NAMED)
    assert np.asarray(export["crop_runs/export_run/frame_indices"][:]).tolist() == list(range(len(NAMED)))
    # The rows written are the source's named rows: images, boxes, masks, frames, row identity.
    np.testing.assert_array_equal(export["crop_runs/export_run/roi_images"][:], source[f"{CROP}/roi_images"][:][NAMED])
    np.testing.assert_array_equal(
        export["crop_runs/export_run/bbox_norm_coords"][:], source[f"{CROP}/bbox_norm_coords"][:][NAMED])
    np.testing.assert_array_equal(
        export["subject_mask_runs/export_run/masks_roi"][:],
        (np.asarray(source[f"{REFINED}/masks_roi"][:]) > 0).astype(np.uint8)[NAMED])
    np.testing.assert_array_equal(
        export["source_index/source_frame_idx"][:], np.asarray(source[f"{CROP}/frame_indices"][:])[NAMED])
    # The drawn mask is nowhere in the export, and its validity is not either.
    written = sv.refined_run_row_validity_terms(store, RUN).valid
    assert bool(written[UNNAMED[0], 0])  # what was written says the cell is valid
    np.testing.assert_array_equal(export["subject_mask_runs/export_run/target_valid_channels"][:], written[NAMED])
    total = sum(int(np.asarray(export[name][:]).shape[0]) for name in ("splits/train_indices", "splits/val_indices",
                                                                       "splits/test_indices"))
    assert total == len(NAMED)


def test_the_mask_export_says_which_rows_it_left_out_and_why(tmp_path: Path) -> None:
    store = _reviewed_hybrid(tmp_path)
    training_export = _training_export(_mask_export(store, tmp_path / "out.zarr"))
    assert training_export[ROWS_LEFT_OUT_FOR_UNNAMED_PIXELS_KEY] == [{
        "source_index": 0,
        "source_crop_run": fx.CROP_RUN,
        "rule": CROP_ROWS_EXCLUDED_FOR_UNNAMED_PIXELS_RULE,
        "crop_row_count": ROWS,
        "excluded_row_count": len(UNNAMED),
        "excluded_row_reasons": {FALLBACK: len(UNNAMED)},
        "excluded_rows": UNNAMED,
        "left_out_row_count": len(UNNAMED),
        "left_out_rows": UNNAMED,
    }]
    # Said once: the validity rule of the rows exported carries no exclusion.
    (seeded,) = training_export["seed_validity"]
    assert seeded["rule"] == sv.EXPORT_RULE and "rows_excluded_for_unnamed_crop_pixels" not in seeded
    (record,) = training_export[sd.SOURCE_RUN_DIGESTS_KEY]["sources"]
    assert record["row_validity_rule"] == sv.EXPORT_RULE
    # The same record is in the run provenance of both export runs.
    for run in ("crop_runs/export_run", "subject_mask_runs/export_run"):
        params = _open(tmp_path / "out.zarr")[run].attrs["run_provenance"]["params"]
        assert params[ROWS_LEFT_OUT_FOR_UNNAMED_PIXELS_KEY] == training_export[ROWS_LEFT_OUT_FOR_UNNAMED_PIXELS_KEY]


@pytest.mark.parametrize("unnamed", [[], list(range(ROWS))], ids=["every row named", "no row named"])
def test_a_crop_run_that_names_every_row_or_none_exports_every_row_and_records_nothing(
    tmp_path: Path, unnamed
) -> None:
    """A run with no named row excludes nothing: most crop runs made before pixel formats were named."""

    store = _hybrid_store(tmp_path / "rec_training.zarr", unnamed=[])
    _seed(store, tmp_path, **_sealed(unnamed=[]))
    if unnamed:
        fx.mark_fallback_rows(store, unnamed)  # every row a fallback row: the run names no row
    _unseeded_editable(store)  # a reviewed run that was never seeded
    _approve_all(store, "refined_older")
    root = _open(store, "r+")
    root.attrs.update({"dataset_id": "rec_plain", "session_uuid": "rec_plain"})
    if "bbox_norm_coords" not in root[CROP]:
        root[CROP].create_array("bbox_norm_coords", data=np.zeros((ROWS, 4), dtype=np.float32))
    from fisheye.shared.zarr.crop_consumer import crop_run_row_pixel_sources

    assert crop_run_row_pixel_sources(root[CROP], run_id=fx.CROP_RUN)["named_row_count"] == ROWS - len(unnamed)
    out = _mask_export(store, tmp_path / "out.zarr", run="refined_older")
    export = _open(out)
    assert np.asarray(export["source_index/source_roi_idx"][:]).tolist() == list(range(ROWS))
    assert ROWS_LEFT_OUT_FOR_UNNAMED_PIXELS_KEY not in _training_export(out)
    assert _statuses(out) == ["unchanged"]


def test_two_sources_keep_their_rows_apart_when_one_leaves_rows_out(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    first = _reviewed_hybrid(tmp_path / "a")
    second = _reviewed_hybrid(tmp_path / "b", unnamed=[])
    _open(second, "r+").attrs.update({"dataset_id": "rec_other", "session_uuid": "rec_other"})
    out = tmp_path / "out.zarr"
    mask_export.export_merged_subject_mask_training_zarr_from_sources(
        source_specs=[mask_export.SubjectMergeSourceSpec(path, subject_run=RUN,
                                                         stage_group="refined_subject_masks_runs")
                      for path in (first, second)],
        out_zarr=out, subject_label_schema="subject_v1_lr", run_name="export_run",
    )
    export = _open(out)
    assert np.asarray(export["source_index/source_dataset_idx"][:]).tolist() == [0] * len(NAMED) + [1] * ROWS
    assert np.asarray(export["source_index/source_roi_idx"][:]).tolist() == NAMED + list(range(ROWS))
    np.testing.assert_array_equal(
        export["crop_runs/export_run/roi_images"][:],
        np.concatenate([_open(first)[f"{CROP}/roi_images"][:][NAMED], _open(second)[f"{CROP}/roi_images"][:]]))
    (left_out,) = _training_export(out)[ROWS_LEFT_OUT_FOR_UNNAMED_PIXELS_KEY]
    assert (left_out["source_index"], left_out["left_out_rows"]) == (0, UNNAMED)
    assert _statuses(out) == ["unchanged", "unchanged"]
    assert mask_export.compare_export_with_sources(out, [first, second])["equal"] is True


def test_the_source_record_holds_what_decided_the_rows_and_the_check_sees_each_change(
    tmp_path: Path, capsys
) -> None:
    store = _reviewed_hybrid(tmp_path)
    out = _mask_export(store, tmp_path / "out.zarr")
    (record,) = _training_export(out)[sd.SOURCE_RUN_DIGESTS_KEY]["sources"]
    label_arrays = {entry["path"]: entry for entry in record["labels"]["arrays"]}
    # The crop run's per-row evidence, whole and as stored; the crop run is a label run.
    for name in ("pixel_source_codes", "fallback_reason_codes", "source_crop_meta_row_indices",
                 "source_crop_video_frame_indices", "source_crop_local_frame_ids"):
        assert label_arrays[f"{CROP}/{name}"]["rows"] == "all", name
        assert label_arrays[f"{CROP}/{name}"]["shape"] == [ROWS], name
    # Masks and crops are read and digested whole (the rows left out with the rest); no part selects rows.
    assert label_arrays[f"{REFINED}/masks_roi"]["shape"][0] == ROWS
    assert record["images"]["arrays"][0]["shape"][0] == ROWS
    assert record["labels"]["selected_rows"] is None and record["images"]["selected_rows"] is None
    # What the rule asked of the crop run decides the image rows too: it is in both parts.
    for part in sd.PARTS:
        names = {entry["name"] for entry in record[part]["attributes"] if entry["path"] == CROP}
        assert {"training_materialization_provider", "source_pixels", "acquisition_encoder_contract",
                "pixel_source_code_map", "pixel_verification", "run_manifest"} <= names, part
    assert _statuses(out) == ["unchanged"]
    assert check.main(["--export", str(out)]) == 0
    capsys.readouterr()

    def changed(edit) -> list[str]:
        """The statuses after ``edit`` of the crop run, which is then undone."""

        crop = _open(store, "r+")[CROP]
        saved = {name: np.asarray(crop[name][:]) for name in crop.array_keys() if crop[name].ndim == 1}
        attrs = dict(crop.attrs)
        edit(crop)
        try:
            exit_code = check.main(["--export", str(out)])
            printed = capsys.readouterr().out
            assert exit_code != 0 and "unchanged" not in printed.splitlines()[-1], printed
            return _statuses(out)
        finally:
            for name, values in saved.items():
                crop[name][:] = values
            crop.attrs.clear()
            crop.attrs.update(attrs)

    def becomes_fallback(crop) -> None:  # a named row would now be left out
        crop["pixel_source_codes"][NAMED[0]] = 1

    def becomes_crop_video(crop) -> None:  # a row left out would now be exported
        row = UNNAMED[0]
        crop["pixel_source_codes"][row] = 0
        crop["fallback_reason_codes"][row] = 0
        for name in ("source_crop_meta_row_indices", "source_crop_video_frame_indices",
                     "source_crop_local_frame_ids"):
            crop[name][row] = 5

    def contradicts_its_code(crop) -> None:  # a named row whose own evidence no longer agrees
        crop["fallback_reason_codes"][NAMED[1]] = 2

    def loses_its_evidence(crop) -> None:  # no row would be named, so none would be left out
        del crop.attrs["pixel_verification"]

    # The per-row evidence is among the label arrays: a changed value is a label change.
    for edit in (becomes_fallback, becomes_crop_video, contradicts_its_code):
        assert changed(edit) == ["labels_changed"], edit.__name__
    # An attribute the rule asked for is in both parts: it decides the image rows as well.
    assert changed(loses_its_evidence) == ["labels_and_images_changed"]
    # Undone: unchanged again, by the same command.
    assert _statuses(out) == ["unchanged"] and check.main(["--export", str(out)]) == 0


def test_a_change_to_a_row_that_was_left_out_is_a_change_of_what_was_read(tmp_path: Path) -> None:
    """The rows left out are read and digested with the rest, so the record errs on the side of saying so."""

    store = _reviewed_hybrid(tmp_path)
    out = _mask_export(store, tmp_path / "out.zarr")
    root = _open(store, "r+")
    root[f"{CROP}/roi_images"][UNNAMED[0], 0, 0] ^= 1
    assert _statuses(out) == ["images_changed"]
    _draw(store, UNNAMED[1])
    assert _statuses(out) == ["labels_and_images_changed"]
    # The export itself still holds what its sources give for the rows it exports.
    assert mask_export.compare_export_with_sources(out, [store])["equal"] is True


def test_the_comparison_with_the_sources_follows_the_rows_that_remain(tmp_path: Path) -> None:
    store = _reviewed_hybrid(tmp_path)
    out = _mask_export(store, tmp_path / "out.zarr")
    assert mask_export.compare_export_with_sources(out, [store]) == {
        "equal": True, "problems": [], "sources": [{"dataset_id": "rec_seed", "equal": True}]}
    # A crop pixel of an exported row changes: the comparison names the source.
    _open(store, "r+")[f"{CROP}/roi_images"][NAMED[1], 0, 0] ^= 1
    result = mask_export.compare_export_with_sources(out, [store])
    assert result["equal"] is False and any("crop images differ" in line for line in result["problems"])
    _open(store, "r+")[f"{CROP}/roi_images"][NAMED[1], 0, 0] ^= 1
    # One more fallback row. The run is from a v4 seed, whose record of the unnamed rows the crop
    # run no longer matches: the source can no longer be read as the export read it.
    _open(store, "r+")[f"{CROP}/pixel_source_codes"][NAMED[0]] = 1
    result = mask_export.compare_export_with_sources(out, [store])
    assert result["equal"] is False
    assert any("cannot be read as the export read it" in line and "changed since the seed was written" in line
               for line in result["problems"])


def test_the_comparison_reports_a_never_seeded_source_that_now_leaves_out_another_row(tmp_path: Path) -> None:
    store = _hybrid_seeded(tmp_path)
    _distinct_rows(store)
    _unseeded_editable(store)
    _approve_all(store, "refined_older")
    out = _mask_export(store, tmp_path / "out.zarr", run="refined_older")
    assert mask_export.compare_export_with_sources(out, [store])["equal"] is True
    # One more fallback row: the source now gives fewer rows than the export holds.
    _open(store, "r+")[f"{CROP}/pixel_source_codes"][NAMED[0]] = 1
    result = mask_export.compare_export_with_sources(out, [store])
    assert result["equal"] is False and any(f"has {len(NAMED) - 1} rows" in line for line in result["problems"])


def test_a_recorded_selection_covers_the_rows_exported_and_not_the_rows_left_out(tmp_path: Path) -> None:
    store = _reviewed_hybrid(tmp_path)
    out = tmp_path / "out.zarr"
    mask_export.export_merged_subject_mask_training_zarr(
        store, out, run_name="export_run", source_stage_group="refined_subject_masks_runs", subject_run=RUN,
        subject_label_schema="subject_v1_lr", record_source_selection=True,
    )
    training_export = _training_export(out)
    (selection,) = training_export[EXPORT_SOURCE_DIGESTS_KEY]
    (covered,) = selection["coverage"]["runs"]
    assert covered["rows"] == NAMED
    assert sorted(row for rows in covered["splits"].values() for row in rows) == NAMED
    assert np.asarray(_open(out)["source_index/source_roi_idx"][:]).tolist() == NAMED
    # The digest is the one of exactly those rows, taken from the store.
    from fisheye.shared.training_selection_digest import training_selection_digest

    again = training_selection_digest(
        store, dataset_id="rec_seed", target_label_schema_id="subject_v1_lr",
        runs=[{"refined_run": RUN, "rows": NAMED, "splits": covered["splits"]}])
    assert again["tree_sha256"] == selection["tree_sha256"]
    # A label written to a row that was left out does not change it; one on an exported row does.
    _draw(store, UNNAMED[0])
    unchanged = training_selection_digest(
        store, dataset_id="rec_seed", target_label_schema_id="subject_v1_lr",
        runs=[{"refined_run": RUN, "rows": NAMED, "splits": covered["splits"]}])
    assert unchanged["tree_sha256"] == selection["tree_sha256"]
    assert training_export[ROWS_LEFT_OUT_FOR_UNNAMED_PIXELS_KEY][0]["left_out_rows"] == UNNAMED


def test_a_run_whose_rows_are_not_its_crop_rows_in_order_is_refused_when_rows_are_left_out(tmp_path: Path) -> None:
    """The export pairs mask row i with crop row i; the exclusion follows ``source_crop_row_ids``."""

    store = _hybrid_seeded(tmp_path)
    _unseeded_editable(store)  # a reviewed run that was never seeded, on the same crop run
    _approve_all(store, "refined_older")
    ids = _open(store, "r+")["refined_subject_masks_runs/refined_older/source_crop_row_ids"]
    assert np.asarray(ids[:]).tolist() == list(range(ROWS))
    ids[:] = np.asarray([1, 0, 2, 3, 4], dtype=ids.dtype)  # rows 0 and 1 swapped
    with pytest.raises(ValueError, match="cannot be matched to the crop images it copies"):
        _mask_export(store, tmp_path / "out.zarr", run="refined_older")
    # A run from a v4 seed in that state is refused earlier: its seed names other rows.
    _editable(store)
    _approve_all(store)
    ids = _open(store, "r+")[f"{REFINED}/source_crop_row_ids"]
    ids[:] = np.asarray([1, 0, 2, 3, 4], dtype=ids.dtype)
    with pytest.raises(ValueError, match="changed since the seed was written"):
        _mask_export(store, tmp_path / "out_seeded.zarr")



# --- the keypoint export ---------------------------------------------------------------

KP_RUN = "keypoints_runs/kp_pose_001"
KP_SKELETON = THREE_POINT_SKELETON


def _keypoint_source(tmp_path: Path, monkeypatch, *, success, fallback_frame_count: int = 2):
    """Keypoint labels on a crop run made by the acquisition-hybrid writer, its first rows fallback rows."""

    built = build_acquisition_crop_training_store(
        tmp_path, monkeypatch, lossy_qp=29, fallback_frame_count=fallback_frame_count)
    root = _open(built.store, "r+")
    crop = root[f"crop_runs/{built.crop_run}"]
    rows = int(crop["roi_images"].shape[0])
    run = root.require_group("keypoints_runs").create_group("kp_pose_001")
    run.attrs.update({
        "source_crop_run": built.crop_run, "method": "traditional_pose", "skeleton_id": "pose_skel_shared",
        "kpt_shape": [3, 2],
        "pose_schema": {"name": "pose_skel_shared_schema", "skeleton_id": "pose_skel_shared",
                        "kpt_shape": [3, 2], "edges": KP_SKELETON},
        "keypoint_skeleton": KP_SKELETON, "keypoint_labels": ["kpt_0", "kpt_1", "kpt_2"],
    })
    rng = np.random.default_rng(11)
    run.create_array("keypoints_roi", data=rng.uniform(10, 300, size=(rows, 3, 2)).astype(np.float32))
    run.create_array("detection_success", data=np.asarray(success, dtype=np.bool_))
    manifest = {
        "input_format": "gray", "source_type": "refined", "set_id": "pose_named_rows_v001",
        "pose_schema": {"kpt_shape": [3, 3], "skeleton": KP_SKELETON},
        "datasets": [{
            "name": "hybrid", "dataset_id": "hybrid_ds", "recording_id": "recording_hybrid",
            "leakage_group": {"id": "recording:recording_hybrid", "source": "recording_fallback"},
            "zarr_path": str(built.store), "input_format": "gray", "source_crop_run": built.crop_run,
            "keypoint_run": "kp_pose_001", "source_type_resolved": "refined",
        }],
    }
    return built, manifest


def _keypoint_export(tmp_path: Path, manifest: dict, *, name: str = "merged.zarr", **overrides):
    manifest_path = tmp_path / f"{name}.manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    out = tmp_path / name
    arguments = dict(
        manifest_payload=manifest, manifest_path=manifest_path, out_zarr=out, merged_dataset_id=None,
        overwrite=True, train_ratio=0.5, val_ratio=0.5, test_ratio=0.0, seed=42, copy_batch_size=2,
        row_gate_policy="raw_success", invocation={},
    )
    arguments.update(overrides)
    result = keypoint_export._export_merged(**arguments)
    return out, result


def test_keypoints_on_a_fallback_row_are_not_exported(tmp_path: Path, monkeypatch) -> None:
    # The row gate selects all three rows; rows 0 and 1 are full-frame fallback rows.
    built, manifest = _keypoint_source(tmp_path, monkeypatch, success=[True, True, True])
    crop = f"crop_runs/{built.crop_run}"
    source = _open(built.store)
    assert np.asarray(source[f"{crop}/pixel_source_codes"][:]).tolist() == [1, 1, 0]
    out, result = _keypoint_export(tmp_path, manifest)
    export = _open(out)
    assert result.total_samples == 1
    assert np.asarray(export["source_index/source_roi_idx"][:]).tolist() == [2]
    run = result.run_name
    np.testing.assert_array_equal(export[f"crop_runs/{run}/roi_images"][:], source[f"{crop}/roi_images"][2:3])
    np.testing.assert_array_equal(
        export[f"keypoints_runs/{run}/keypoints_roi"][:], source[f"{KP_RUN}/keypoints_roi"][2:3])
    # Every array of the export has one entry per exported row or one per source: here, one.
    arrays = [(name, array) for name, array in _arrays(export) if not name.startswith("splits/")]
    assert len(arrays) > 10 and all(array.ndim >= 1 and int(array.shape[0]) == 1 for _name, array in arrays), [
        (name, array.shape) for name, array in arrays if array.ndim < 1 or int(array.shape[0]) != 1]
    names = {name for name, _array in arrays}
    assert {f"crop_runs/{run}/roi_images", f"crop_runs/{run}/bbox_norm_coords",
            f"keypoints_runs/{run}/keypoints_roi", f"keypoints_runs/{run}/detection_success",
            f"keypoints_runs/{run}/keypoint_visibility", "source_index/source_dataset_idx",
            "source_index/source_frame_idx", "source_index/source_roi_idx"} <= names
    assert sum(int(export[f"splits/{name}"].shape[0]) for name in ("train_indices", "val_indices")) == 1
    training_export = _training_export(out)
    assert training_export[ROWS_LEFT_OUT_FOR_UNNAMED_PIXELS_KEY] == [{
        "source_index": 0, "source_crop_run": built.crop_run, "rule": CROP_ROWS_EXCLUDED_FOR_UNNAMED_PIXELS_RULE,
        "crop_row_count": 3, "excluded_row_count": 2, "excluded_row_reasons": {FALLBACK: 2},
        "excluded_rows": [0, 1], "left_out_row_count": 2, "left_out_rows": [0, 1],
    }]
    assert training_export["row_gate"]["per_policy_counts"] == {"raw_success": 1}
    (spec,) = result.source_specs
    assert (spec.sample_count, spec.row_gate_selected, spec.row_gate_total) == (1, 1, 3)
    assert spec.rows_left_out == training_export[ROWS_LEFT_OUT_FOR_UNNAMED_PIXELS_KEY][0]
    # What the set says of the pixels (the merged manifest's per-source contract): the name the
    # export gives any materialized training crop run without a whole-run contract. Every row
    # exported is in fact a row named orange_mono_pynvvc_luma_uint8_v1; the set does not say so yet.
    assert spec.roi_pixel_contract_name == "palette_training_crop_materialization_gray_uint8_v1"
    assert _statuses(out) == ["unchanged"]


def test_a_hybrid_crop_run_without_a_stamped_contract_is_resolved_by_its_name(tmp_path: Path, monkeypatch) -> None:
    """The export opens each run at its own path, where the group has no name of its own.

    Such a run (one written before the writer stamped ``roi_pixel_contract``, or any run with
    fallback rows) was refused with "Crop run_id must be one exact nonempty group name".
    """

    built, manifest = _keypoint_source(tmp_path, monkeypatch, success=[True, True, True], fallback_frame_count=0)
    crop = _open(built.store, "r+")[f"crop_runs/{built.crop_run}"]
    assert crop.attrs["roi_pixel_contract_name"] == "orange_mono_pynvvc_luma_uint8_v1"
    del crop.attrs["roi_pixel_contract_name"]
    del crop.attrs["roi_pixel_contract"]
    _out, result = _keypoint_export(tmp_path, manifest)
    (spec,) = result.source_specs
    assert result.total_samples == 3 and spec.rows_left_out is None
    assert spec.roi_pixel_contract_name == "orange_mono_pynvvc_luma_uint8_v1"


def test_the_keypoint_export_counts_only_the_rows_the_row_gate_had_selected_as_left_out(
    tmp_path: Path, monkeypatch
) -> None:
    # The row gate drops row 1 itself; of the two excluded rows only row 0 would have been exported.
    built, manifest = _keypoint_source(tmp_path, monkeypatch, success=[True, False, True])
    out, _result = _keypoint_export(tmp_path, manifest)
    assert np.asarray(_open(out)["source_index/source_roi_idx"][:]).tolist() == [2]
    (record,) = _training_export(out)[ROWS_LEFT_OUT_FOR_UNNAMED_PIXELS_KEY]
    assert (record["excluded_rows"], record["left_out_rows"], record["left_out_row_count"]) == ([0, 1], [0], 1)


def test_a_keypoint_source_whose_selected_rows_are_all_fallback_rows_contributes_no_row(
    tmp_path: Path, monkeypatch
) -> None:
    """As for any source the row gate leaves empty: it stays listed, with its record, and gives no row."""

    (tmp_path / "hybrid").mkdir()
    built, manifest = _keypoint_source(tmp_path / "hybrid", monkeypatch, success=[True, True, False])
    plain = tmp_path / "plain.zarr"
    _write_source_pose_zarr(plain, skeleton_id="pose_skel_shared", roi_hw=(384, 384))
    manifest["datasets"].append({
        "name": "plain", "dataset_id": "plain_ds", "recording_id": "recording_plain",
        "leakage_group": {"id": "recording:recording_plain", "source": "recording_fallback"},
        "zarr_path": str(plain), "input_format": "gray", "source_crop_run": "crop_pose_001",
        "keypoint_run": "kp_pose_001", "source_type_resolved": "refined",
    })
    out, result = _keypoint_export(tmp_path, manifest)
    export = _open(out)
    assert np.asarray(export["source_index/source_dataset_idx"][:]).tolist() == [1, 1, 1]
    assert [spec.sample_count for spec in result.source_specs] == [0, 3]
    training_export = _training_export(out)
    (record,) = training_export[ROWS_LEFT_OUT_FOR_UNNAMED_PIXELS_KEY]
    assert (record["source_index"], record["left_out_rows"]) == (0, [0, 1])
    first, second = training_export[sd.SOURCE_RUN_DIGESTS_KEY]["sources"]
    assert first["dataset_id"] == "hybrid_ds" and first["images"]["arrays"][0]["shape"][0] == 0
    # The plain source asked its crop run one thing, which it already recorded with the pixel contract.
    assert not [path for path in (entry["path"] for entry in second["labels"]["arrays"])
                if path.endswith("pixel_source_codes")]
    assert _statuses(out) == ["unchanged", "unchanged"]
    # Alone, such a source gives an export with no row, as a source the row gate empties does today.
    manifest["datasets"] = manifest["datasets"][:1]
    alone, result = _keypoint_export(tmp_path, manifest, name="alone.zarr")
    assert result.total_samples == 0 and int(_open(alone)["source_index/source_roi_idx"].shape[0]) == 0


def test_a_hybrid_keypoint_source_without_fallback_rows_exports_every_selected_row(
    tmp_path: Path, monkeypatch
) -> None:
    built, manifest = _keypoint_source(tmp_path, monkeypatch, success=[True, False, True], fallback_frame_count=0)
    out, _result = _keypoint_export(tmp_path, manifest)
    assert np.asarray(_open(out)["source_index/source_roi_idx"][:]).tolist() == [0, 2]
    assert ROWS_LEFT_OUT_FOR_UNNAMED_PIXELS_KEY not in _training_export(out)
    # Its record holds what the rule read to find that no row is excluded, so a row that later
    # becomes a fallback row shows.
    (record,) = _training_export(out)[sd.SOURCE_RUN_DIGESTS_KEY]["sources"]
    crop = f"crop_runs/{built.crop_run}"
    assert f"{crop}/pixel_source_codes" in [entry["path"] for entry in record["labels"]["arrays"]]
    assert _statuses(out) == ["unchanged"]
    _open(built.store, "r+")[f"{crop}/pixel_source_codes"][0] = 1
    assert _statuses(out) == ["labels_changed"]


def test_the_keypoint_source_record_holds_what_decided_the_rows_and_the_check_sees_each_change(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    built, manifest = _keypoint_source(tmp_path, monkeypatch, success=[True, True, True])
    crop = f"crop_runs/{built.crop_run}"
    out, _result = _keypoint_export(tmp_path, manifest)
    (record,) = _training_export(out)[sd.SOURCE_RUN_DIGESTS_KEY]["sources"]
    arrays = {entry["path"]: entry for entry in record["labels"]["arrays"]}
    # The per-row evidence decided the rows: it is digested whole, like the success array.
    for name in ("pixel_source_codes", "fallback_reason_codes", "source_crop_meta_row_indices",
                 "source_crop_video_frame_indices", "source_crop_local_frame_ids"):
        assert (arrays[f"{crop}/{name}"]["rows"], arrays[f"{crop}/{name}"]["shape"]) == ("all", [3]), name
    assert arrays[f"{KP_RUN}/keypoints_roi"]["rows"] == "selected"
    assert arrays[f"{KP_RUN}/keypoints_roi"]["shape"][0] == 1
    for part in sd.PARTS:
        names = {entry["name"] for entry in record[part]["attributes"] if entry["path"] == crop}
        assert {"training_materialization_provider", "source_pixels", "acquisition_encoder_contract",
                "pixel_source_code_map", "pixel_verification", "run_manifest",
                "source_crop_compression"} <= names, part
    assert check.main(["--export", str(out)]) == 0
    capsys.readouterr()

    def changed(edit) -> list[str]:
        group = _open(built.store, "r+")[crop]
        saved = {name: np.asarray(group[name][:]) for name in group.array_keys() if group[name].ndim == 1}
        attrs = dict(group.attrs)
        edit(group)
        try:
            exit_code = check.main(["--export", str(out)])
            printed = capsys.readouterr().out
            assert exit_code != 0 and "unchanged" not in printed.splitlines()[-1], printed
            return _statuses(out)
        finally:
            for name, values in saved.items():
                group[name][:] = values
            group.attrs.clear()
            group.attrs.update(attrs)

    def becomes_fallback(group) -> None:  # the one exported row would now be left out
        group["pixel_source_codes"][2] = 1

    def becomes_crop_video(group) -> None:  # a row left out would now be exported
        group["pixel_source_codes"][0] = 0
        group["fallback_reason_codes"][0] = 0
        for name in ("source_crop_meta_row_indices", "source_crop_video_frame_indices",
                     "source_crop_local_frame_ids"):
            group[name][0] = 0

    def contradicts_its_code(group) -> None:
        group["fallback_reason_codes"][2] = 2

    for edit in (becomes_fallback, becomes_crop_video, contradicts_its_code):
        assert changed(edit) == ["labels_changed"], edit.__name__
    assert changed(lambda group: group.attrs.__delitem__("pixel_verification")) == ["labels_and_images_changed"]
    assert _statuses(out) == ["unchanged"]


def test_a_keypoint_source_whose_crop_run_cannot_be_named_by_row_is_asked_one_thing(tmp_path: Path) -> None:
    """Its record and its export are what they were: the provider attribute was already recorded."""

    plain = tmp_path / "plain.zarr"
    _write_source_pose_zarr(plain, skeleton_id="pose_skel_shared")
    manifest = {
        "input_format": "gray", "source_type": "refined", "set_id": "pose_plain_v001",
        "pose_schema": {"kpt_shape": [3, 3], "skeleton": KP_SKELETON},
        "datasets": [{
            "name": "plain", "dataset_id": "plain_ds", "recording_id": "recording_plain",
            "leakage_group": {"id": "recording:recording_plain", "source": "recording_fallback"},
            "zarr_path": str(plain), "input_format": "gray", "source_crop_run": "crop_pose_001",
            "keypoint_run": "kp_pose_001",
        }],
    }
    manifest["pose_schema"]["skeleton"] = THREE_POINT_SKELETON
    out, _result = _keypoint_export(tmp_path, manifest)
    (record,) = _training_export(out)[sd.SOURCE_RUN_DIGESTS_KEY]["sources"]
    crop = "crop_runs/crop_pose_001"
    assert [(e["name"], e["present"]) for e in record["images"]["attributes"] if e["path"] == crop] == [
        ("roi_pixel_contract", True), ("roi_pixel_contract_name", False), ("roi_pixel_provider", False),
        ("source_pixels", False), ("training_crop_materialization_binding", False),
        ("training_materialization_provider", False),
    ]
    assert not [e for e in record["labels"]["attributes"]
                if e["path"] == crop and e["name"] != "detection_source_type"]
    assert f"{crop}/pixel_source_codes" not in record["labels"]["absent"]
    # The crop run becomes one that can be named by row: the attribute that says so was recorded.
    _open(plain, "r+")[crop].attrs["training_materialization_provider"] = "sampled_acquisition_crop_video_hybrid"
    assert _statuses(out) == ["images_changed"]


# --- a crop run the pixel reader refuses: its naming cannot be judged ------------------

# The two refusals the reader gives on real July 2026 crop runs, reproduced on fixtures
# with made-up values (tests/unit/fisheye/test_crop_run_rows_excluded_for_unnamed_pixels.py).
REFUSED_CROP_RUNS = {
    "crop-video contract of another shape": (
        lambda run_id: crop_video_run_with_a_contract_of_another_shape_attrs(), CROP_VIDEO_CONTRACT_REFUSAL),
    "run_manifest of another schema": (
        lambda run_id: {"run_manifest": run_manifest_of_another_schema(run_id)}, OTHER_SCHEMA_MANIFEST_REFUSAL),
}
NOT_JUDGED_KEY = "sources_whose_crop_pixel_naming_could_not_be_judged"
PLAIN_CROP = "crop_runs/crop_001"
PLAIN_REFINED = "refined_subject_masks_runs/refined_subject_masks_001"


def _plain_reviewed(path: Path) -> Path:
    """A reviewed run that was never seeded, on a crop run made before pixel formats were named."""

    _write_source_subject_zarr(path, dataset_id="ds_plain", session_uuid="ds_plain",
                               include_body=True, include_swim_bladder=True)
    _write_refined_subject_source(path)
    rng = np.random.default_rng(3)
    root = _open(path, "r+")
    root[f"{PLAIN_CROP}/roi_images"][:] = rng.integers(0, 255, size=(4, 16, 16), dtype=np.uint8)
    root[f"{PLAIN_REFINED}/masks_roi"][:] = rng.integers(0, 2, size=(4, 4, 16, 16), dtype=np.uint8)
    return path


def _plain_export(store: Path, out: Path) -> Path:
    return _mask_export(store, out, run="refined_subject_masks_001")


def _refuse(store: Path, crop: str, name: str) -> str:
    """Give the crop run the declared state the reader refuses; return the refusal it then raises."""

    attrs, text = REFUSED_CROP_RUNS[name]
    _open(store, "r+")[crop].attrs.update(attrs(crop.rpartition("/")[2]))
    with pytest.raises(CropRunDeclaredStateRefusal) as raised:
        crop_run_rows_excluded_for_unnamed_pixels(_open(store)[crop], run_id=crop.rpartition("/")[2])
    assert str(raised.value).startswith(text)
    return str(raised.value)


def _content(out: Path) -> dict:
    """Every array of an export (dtype, shape, values) and every attribute but what differs by construction."""

    root = _open(out)
    arrays = {name: (array.dtype.str, tuple(array.shape), np.asarray(array[...]).tolist())
              for name, array in _arrays(root)}
    training_export = {key: value for key, value in dict(root.attrs["training_export"]).items()
                       if key not in ("created_at_utc", sd.SOURCE_RUN_DIGESTS_KEY, NOT_JUDGED_KEY)}
    return {"arrays": arrays, "training_export": training_export}


@pytest.mark.parametrize("name", sorted(REFUSED_CROP_RUNS))
def test_a_run_not_from_a_v4_seed_exports_as_before_and_the_set_says_its_naming_was_not_judged(
    tmp_path: Path, name: str
) -> None:
    store = _plain_reviewed(tmp_path / "plain.zarr")
    before = _plain_export(store, tmp_path / "before.zarr")
    assert NOT_JUDGED_KEY not in _training_export(before)
    reason = _refuse(store, PLAIN_CROP, name)

    out = _plain_export(store, tmp_path / "out.zarr")
    # Every array and every other attribute is what the same store exported before its crop
    # run was in that state (against origin/main: the preservation comparison).
    assert _content(out) == _content(before)
    assert int(_open(out)["source_index/source_roi_idx"].shape[0]) == 4
    training_export = _training_export(out)
    assert training_export[NOT_JUDGED_KEY] == [{
        "source_index": 0, "source_crop_run": "crop_001", "rule": CROP_ROWS_EXCLUDED_FOR_UNNAMED_PIXELS_RULE,
        "outcome": "not_judged_every_row_exported", "reason": reason,
    }]
    assert ROWS_LEFT_OUT_FOR_UNNAMED_PIXELS_KEY not in training_export and "seed_validity" not in training_export
    (record,) = training_export[sd.SOURCE_RUN_DIGESTS_KEY]["sources"]
    assert record["row_validity_rule"] is None
    # The part digests are those of the export made before: no array was added.
    (earlier,) = _training_export(before)[sd.SOURCE_RUN_DIGESTS_KEY]["sources"]
    for part in sd.PARTS:
        assert record[part]["sha256"] == earlier[part]["sha256"] and record[part]["arrays"] == earlier[part]["arrays"]


@pytest.mark.parametrize("name", sorted(REFUSED_CROP_RUNS))
def test_the_check_reads_a_refused_crop_run_as_changed_once_it_is_repaired(tmp_path: Path, name: str, capsys) -> None:
    """What the reader asked before it refused is recorded, the attribute it refused on included."""

    store = _plain_reviewed(tmp_path / "plain.zarr")
    _refuse(store, PLAIN_CROP, name)
    out = _plain_export(store, tmp_path / "out.zarr")
    (record,) = _training_export(out)[sd.SOURCE_RUN_DIGESTS_KEY]["sources"]
    refused_on = "roi_pixel_contract" if name.startswith("crop-video") else "run_manifest"
    for part in sd.PARTS:
        entry = next(e for e in record[part]["attributes"] if (e["path"], e["name"]) == (PLAIN_CROP, refused_on))
        assert entry["present"] is True
    assert _statuses(out) == ["unchanged"] and check.main(["--export", str(out)]) == 0
    capsys.readouterr()
    # The crop run's metadata is repaired: a re-export could now judge its rows.
    crop = _open(store, "r+")[PLAIN_CROP]
    for attribute in ("roi_pixel_contract", "roi_pixel_contract_name", "run_manifest"):
        if attribute in crop.attrs:
            del crop.attrs[attribute]
    crop_run_rows_excluded_for_unnamed_pixels(_open(store)[PLAIN_CROP], run_id="crop_001")  # no longer refused
    assert check.main(["--export", str(out)]) != 0
    assert "unchanged" not in capsys.readouterr().out.splitlines()[-1]
    assert _statuses(out) == ["labels_and_images_changed"]


@pytest.mark.parametrize("name", sorted(REFUSED_CROP_RUNS))
def test_readers_outside_the_export_get_what_they_got_for_a_run_not_from_a_v4_seed(tmp_path: Path, name: str) -> None:
    from fisheye.training import native_mask_tail_review as native

    # A reviewed run that was never seeded: unrestricted before the rule, and still.
    store = _plain_reviewed(tmp_path / "plain.zarr")
    reason = _refuse(store, PLAIN_CROP, name)
    labels = ["subject_body", "eye_left", "eye_right", "swim_bladder"]
    group = _open(store)[PLAIN_REFINED]
    kwargs = dict(stage_group="refined_subject_masks_runs", mask_labels=labels, rows=4, label="plain")
    assert sv.refined_run_row_validity(store, "refined_subject_masks_001") is None
    assert sv.training_row_validity(group, **kwargs) is None
    detail = sv.training_row_validity_detail(group, **kwargs)
    assert detail.valid is None and detail.written is None
    assert detail.export_rule(None) == sv.EXPORT_RULE == sv.validity_export_rule(None)
    exclusion = detail.exclusion
    assert (exclusion.excluded_row_count, exclusion.not_judged_reason) == (0, reason)
    assert exclusion.resolved and exclusion.not_resolved_reason is None and exclusion.record() == {}

    # A run with seed validity whose seed is not a v4 seed, on a crop run that cannot be named by
    # row: its written validity, the same rule name, and the same keypoint-from-masks supervision
    # record as without the refusal.
    from tests.unit.fisheye.test_export_subject_mask_seed_validity import _seeded_store

    (tmp_path / "seeded").mkdir()
    seeded = _seeded_store(tmp_path / "seeded")
    assert not crop_run_can_be_named_by_row(_open(seeded)[CROP])
    _editable(seeded)
    _make_v3(seeded)
    seeded_group = lambda: _open(seeded)[REFINED]  # noqa: E731
    seeded_kwargs = dict(stage_group="refined_subject_masks_runs", mask_labels=labels, rows=ROWS, label="seeded")
    written = sv.refined_run_row_validity_terms(seeded, RUN).valid
    supervised_before, record_before = native._mask_supervision(seeded_group(), labels, ROWS, keep_partial=True)
    np.testing.assert_array_equal(sv.refined_run_row_validity(seeded, RUN), written)  # judged: nothing excluded
    _refuse(seeded, CROP, name)
    np.testing.assert_array_equal(sv.refined_run_row_validity(seeded, RUN), written)
    detail = sv.training_row_validity_detail(seeded_group(), **seeded_kwargs)
    np.testing.assert_array_equal(detail.valid, written)
    assert detail.valid is detail.written and detail.export_rule(None) == sv.EXPORT_RULE
    supervised, record = native._mask_supervision(seeded_group(), labels, ROWS, keep_partial=True)
    assert set(record) == {"rule", "seed_validity", "seed_valid_sha256", "edit_applied_sha256"}
    assert record["rule"] == native.SEED_SUPERVISION_RULE
    assert {key: record[key] for key in ("seed_validity", "seed_valid_sha256", "edit_applied_sha256")} == {
        key: record_before[key] for key in ("seed_validity", "seed_valid_sha256", "edit_applied_sha256")}
    np.testing.assert_array_equal(supervised, written)
    assert supervised_before.shape == supervised.shape


@pytest.mark.parametrize("name", sorted(REFUSED_CROP_RUNS))
def test_a_run_from_a_v4_seed_is_refused_by_validity_and_by_the_export_when_its_crop_run_is_refused(
    tmp_path: Path, name: str
) -> None:
    store = _reviewed_hybrid(tmp_path)
    reason = _refuse(store, CROP, name)
    for refuse in (
        lambda: sv.refined_run_row_validity(store, RUN),
        lambda: sv.training_row_validity(
            _open(store)["subject_mask_runs/seed_001"], stage_group="subject_mask_runs",
            mask_labels=["subject_body", "eye_left", "eye_right", "swim_bladder"], rows=ROWS,
            label="rec_training.zarr: subject_mask_runs/seed_001"),
    ):
        with pytest.raises(sv.SeedValidityError, match="cannot be judged") as raised:
            refuse()
        assert reason in str(raised.value) and "promptable_subject_mask_seed_v4" in str(raised.value)
        assert isinstance(raised.value.__cause__, CropRunDeclaredStateRefusal)
    with pytest.raises(ValueError, match="cannot be judged") as raised:
        _mask_export(store, tmp_path / "out.zarr")
    # The export names the store and the run, and gives the reader's reason.
    assert f"rec_training.zarr: {REFINED}" in str(raised.value) and reason in str(raised.value)
    assert not (tmp_path / "out.zarr" / "zarr.json").exists() or "training_export" not in dict(
        _open(tmp_path / "out.zarr").attrs)


def test_an_error_of_the_reader_that_is_not_a_refusal_of_the_run_is_not_caught(tmp_path: Path, monkeypatch) -> None:
    """Only the reader's refusal of the run's declared state lets a run go on: nothing wider."""

    from fisheye.shared.zarr import crop_consumer

    store = _plain_reviewed(tmp_path / "plain.zarr")
    for error in (ValueError("a wrong argument"), AssertionError("an internal inconsistency"),
                  OSError("a chunk that cannot be read"), TypeError("a programming error")):
        def raising(*_args, _error=error, **_kwargs):
            raise _error

        with monkeypatch.context() as patched:
            patched.setattr(crop_consumer, "crop_run_rows_excluded_for_unnamed_pixels", raising)
            with pytest.raises(type(error), match=str(error)):
                sv.refined_run_row_validity(store, "refined_subject_masks_001")
            with pytest.raises(type(error), match=str(error)):
                _plain_export(store, tmp_path / "out.zarr")


def test_the_keypoint_export_does_not_ask_a_refused_crop_run_that_is_not_a_hybrid_run(tmp_path: Path) -> None:
    """The crop-video runs the reader refuses are not of the acquisition-hybrid provider: nothing is asked."""

    plain = tmp_path / "plain.zarr"
    _write_source_pose_zarr(plain, skeleton_id="pose_skel_shared")
    manifest = {
        "input_format": "gray", "source_type": "refined", "set_id": "pose_plain_v001",
        "pose_schema": {"kpt_shape": [3, 3], "skeleton": THREE_POINT_SKELETON},
        "datasets": [{
            "name": "plain", "dataset_id": "plain_ds", "recording_id": "recording_plain",
            "leakage_group": {"id": "recording:recording_plain", "source": "recording_fallback"},
            "zarr_path": str(plain), "input_format": "gray", "source_crop_run": "crop_pose_001",
            "keypoint_run": "kp_pose_001",
        }],
    }
    before, _result = _keypoint_export(tmp_path, manifest, name="before.zarr")
    crop = "crop_runs/crop_pose_001"
    _refuse(plain, crop, "crop-video contract of another shape")
    out, result = _keypoint_export(tmp_path, manifest)
    assert result.total_samples == 3 and result.source_specs[0].rows_left_out is None
    assert result.source_specs[0].roi_pixel_contract_name == "orange_mono_pynvvc_luma_uint8_v1"
    training_export = _training_export(out)
    assert NOT_JUDGED_KEY not in training_export and ROWS_LEFT_OUT_FOR_UNNAMED_PIXELS_KEY not in training_export
    (record,) = training_export[sd.SOURCE_RUN_DIGESTS_KEY]["sources"]
    (earlier,) = _training_export(before)[sd.SOURCE_RUN_DIGESTS_KEY]["sources"]
    # The same reads as before: the attributes of the pixel contract, with their new values.
    for part in sd.PARTS:
        assert [(e["path"], e["name"]) for e in record[part]["attributes"]] == [
            (e["path"], e["name"]) for e in earlier[part]["attributes"]]
        assert record[part]["absent"] == earlier[part]["absent"] and record[part]["sha256"] == earlier[part]["sha256"]


def test_the_keypoint_export_refuses_a_hybrid_crop_run_whose_manifest_the_reader_refuses(
    tmp_path: Path, monkeypatch
) -> None:
    """Refused where the pixel contract is resolved, before any row is chosen.

    origin/main refuses such a source too, by another message ("Crop run_id
    must be one exact nonempty group name"), so no keypoint export that
    main makes is lost; the not-judged rule of the mask export is not
    applied here.
    """

    built, manifest = _keypoint_source(tmp_path, monkeypatch, success=[True, True, True])
    crop = f"crop_runs/{built.crop_run}"
    _refuse(built.store, crop, "run_manifest of another schema")
    with pytest.raises(CropRunDeclaredStateRefusal, match="Invalid crop run_manifest"):
        _keypoint_export(tmp_path, manifest)


# --- the row count the naming is decided on is recorded (review of PR #714, S3) -----------


def _grow_by_one_row(store: Path, array_path: str) -> None:
    array = _open(store, "r+")[array_path]
    array.resize((int(array.shape[0]) + 1, *array.shape[1:]))


@pytest.mark.parametrize("seeded", [False, True], ids=["never seeded", "from a v4 seed"])
def test_a_crop_window_array_that_gains_a_row_after_the_export_is_a_recorded_change(
    tmp_path: Path, seeded: bool, capsys
) -> None:
    """After it the reader refuses the crop run, so a re-export gives other rows (or none).

    Only the shape of ``roi_coordinates_full`` is read, so it used to be noted
    only when the refusal happened, and an export made before it read
    ``unchanged``.
    """

    if seeded:
        store, crop, run = _reviewed_hybrid(tmp_path), CROP, RUN
        if "roi_coordinates_full" not in _open(store)[crop]:
            _open(store, "r+")[crop].create_array("roi_coordinates_full", data=np.zeros((ROWS, 2), dtype=np.int32))
    else:
        store, crop, run = _plain_reviewed(tmp_path / "plain.zarr"), PLAIN_CROP, "refined_subject_masks_001"
        _open(store, "r+")[crop].create_array("roi_coordinates_full", data=np.zeros((4, 2), dtype=np.int32))
    rows = int(_open(store)[f"{crop}/roi_images"].shape[0])
    out = _mask_export(store, tmp_path / "out.zarr", run=run)
    (record,) = _training_export(out)[sd.SOURCE_RUN_DIGESTS_KEY]["sources"]
    for part in sd.PARTS:
        counts = {entry["path"]: entry["value"] for entry in record[part]["attributes"]
                  if entry["name"] == "@row_count"}
        assert counts == {f"{crop}/roi_images": rows, f"{crop}/roi_coordinates_full": rows}, part
    assert _statuses(out) == ["unchanged"] and check.main(["--export", str(out)]) == 0
    capsys.readouterr()

    _grow_by_one_row(store, f"{crop}/roi_coordinates_full")
    with pytest.raises(CropRunDeclaredStateRefusal, match="per-row arrays differ in length"):
        crop_run_rows_excluded_for_unnamed_pixels(_open(store)[crop], run_id=crop.rpartition("/")[2])
    assert check.main(["--export", str(out)]) != 0
    assert "unchanged" not in capsys.readouterr().out.splitlines()[-1]
    report = check.check_training_export_source_digests(out)["sources"][0]
    assert report["status"] == "labels_and_images_changed"
    assert any(f"{crop}/roi_coordinates_full @row_count was {rows}, is {rows + 1}" in line
               for line in report["labels"]["attribute_differences"])
    # What a re-export would now do: a run from a v4 seed is refused, any other exports every row.
    if seeded:
        with pytest.raises(ValueError, match="cannot be judged"):
            _mask_export(store, tmp_path / "again.zarr", run=run)
    else:
        again = _mask_export(store, tmp_path / "again.zarr", run=run)
        assert NOT_JUDGED_KEY in _training_export(again)


def test_crop_images_that_gain_a_row_after_a_keypoint_export_are_a_recorded_change(
    tmp_path: Path, monkeypatch
) -> None:
    """The keypoint record digests the crops at the rows exported, so their row count was in nothing."""

    built, manifest = _keypoint_source(tmp_path, monkeypatch, success=[True, True, True])
    crop = f"crop_runs/{built.crop_run}"
    out, _result = _keypoint_export(tmp_path, manifest)
    (record,) = _training_export(out)[sd.SOURCE_RUN_DIGESTS_KEY]["sources"]
    assert {(e["path"], e["value"]) for e in record["labels"]["attributes"] if e["name"] == "@row_count"} == {
        (f"{crop}/roi_images", 3), (f"{crop}/roi_coordinates_full", 3)}
    assert _statuses(out) == ["unchanged"]
    _grow_by_one_row(built.store, f"{crop}/roi_images")
    assert _statuses(out) == ["labels_and_images_changed"]


# --- the seed's unnamed rows and the crop run's must agree (review of PR #714, S2) --------


def _lose_fallback_reason_codes(crop) -> None:
    del crop["fallback_reason_codes"]


def _lose_pixel_verification(crop) -> None:
    del crop.attrs["pixel_verification"]


LOST_EVIDENCE = {"fallback_reason_codes deleted": _lose_fallback_reason_codes,
                 "pixel_verification deleted": _lose_pixel_verification}
LABELS_LR = ["subject_body", "eye_left", "eye_right", "swim_bladder"]


def test_the_layer_that_cannot_import_the_seed_module_uses_its_reason_array_and_code() -> None:
    from fisheye.segmentation import subject_mask_seed_validation as seed_validation

    assert sv.SEED_REASON_ARRAY == seed_validation.SEED_REASON_ARRAY
    assert sv.SEED_REASON_CROP_PIXELS_NOT_NAMED == seed_validation.SEED_REASON_CODES[
        seed_validation.CROP_PIXELS_NOT_NAMED_REASON]


@pytest.mark.parametrize("name", sorted(LOST_EVIDENCE))
def test_a_v4_run_whose_crop_run_lost_a_piece_of_evidence_is_refused_not_exported_whole(
    tmp_path: Path, name: str
) -> None:
    """Without the check the crop run names no row, excludes nothing, and the drawn fallback row is exported."""

    from fisheye.segmentation.subject_mask_seed_validation import (
        rows_without_named_crop_pixels, seed_rows_without_named_crop_pixels)

    store = _reviewed_hybrid(tmp_path)
    _draw(store, UNNAMED[0])
    _unseeded_editable(store)
    _approve_all(store, "refined_older")
    LOST_EVIDENCE[name](_open(store, "r+")[CROP])
    root = _open(store)
    # The seed still says which rows had no named crop pixels; the crop run now excludes none.
    assert seed_rows_without_named_crop_pixels(root, "seed_001") == UNNAMED
    assert rows_without_named_crop_pixels(root, RUN) == UNNAMED
    assert crop_run_rows_excluded_for_unnamed_pixels(root[CROP], run_id=fx.CROP_RUN)["excluded_row_count"] == 0

    seed_label = "rec_training.zarr: subject_mask_runs/seed_001"
    for refuse, who in (
        (lambda: sv.refined_run_row_validity(store, RUN), f"refined_subject_masks_runs/{RUN}"),
        (lambda: sv.refined_run_rows_excluded_for_unnamed_crop_pixels(store, RUN),
         f"refined_subject_masks_runs/{RUN}"),
        (lambda: sv.training_row_validity(
            root["subject_mask_runs/seed_001"], stage_group="subject_mask_runs", mask_labels=LABELS_LR,
            rows=ROWS, label=seed_label), seed_label),
    ):
        with pytest.raises(sv.SeedValidityError, match="changed since the seed was written") as raised:
            refuse()
        message = str(raised.value)
        assert message.startswith(who), message
        # Both sets of rows, and the crop run.
        assert f"wrote rows {UNNAMED} ({len(UNNAMED)} of {ROWS}) as having no named crop pixels" in message
        assert f"crop_runs/{fx.CROP_RUN} now leaves out rows [] (0 of {ROWS})" in message
    assert "was made from mask seed subject_mask_runs/seed_001" in str(raised.value) or "is a mask seed" in str(
        raised.value)
    with pytest.raises(ValueError, match="changed since the seed was written") as raised:
        _mask_export(store, tmp_path / "out.zarr")
    assert f"rec_training.zarr: {REFINED} was made from mask seed subject_mask_runs/seed_001" in str(raised.value)
    assert not (tmp_path / "out.zarr" / "zarr.json").exists() or "training_export" not in dict(
        _open(tmp_path / "out.zarr").attrs)

    # A run that was never seeded has no seed to be held to: it exports as the crop run now says
    # (every row; the crop run names none), as it did before this check.
    assert sv.refined_run_row_validity(store, "refined_older") is None
    out = _mask_export(store, tmp_path / "older.zarr", run="refined_older")
    assert np.asarray(_open(out)["source_index/source_roi_idx"][:]).tolist() == list(range(ROWS))
    training_export = _training_export(out)
    assert ROWS_LEFT_OUT_FOR_UNNAMED_PIXELS_KEY not in training_export and NOT_JUDGED_KEY not in training_export


def test_a_v4_run_whose_crop_run_is_as_it_was_seeded_is_exported_as_before_the_check(tmp_path: Path) -> None:
    store = _reviewed_hybrid(tmp_path)
    assert not sv.refined_run_row_validity(store, RUN)[UNNAMED].any()
    exclusion = sv.refined_run_rows_excluded_for_unnamed_crop_pixels(store, RUN)
    assert np.flatnonzero(exclusion.excluded_rows).tolist() == UNNAMED
    out = _mask_export(store, tmp_path / "out.zarr")
    assert np.asarray(_open(out)["source_index/source_roi_idx"][:]).tolist() == NAMED
    # What the seed said is among what the export read: the check reads a seed whose reasons
    # are edited afterwards as changed.
    (record,) = _training_export(out)[sd.SOURCE_RUN_DIGESTS_KEY]["sources"]
    assert "subject_mask_runs/seed_001/seed_reason_code" in [e["path"] for e in record["labels"]["arrays"]]
    assert _statuses(out) == ["unchanged"]
    reasons = _open(store, "r+")["subject_mask_runs/seed_001/seed_reason_code"]
    reasons[NAMED[0], :] = 13
    assert _statuses(out) == ["labels_changed"]
    with pytest.raises(sv.SeedValidityError, match="changed since the seed was written"):
        sv.refined_run_row_validity(store, RUN)


def test_a_crop_run_that_names_every_row_and_a_seed_that_left_none_unnamed_agree(tmp_path: Path) -> None:
    store = _reviewed_hybrid(tmp_path, unnamed=[])
    assert sv.refined_run_rows_excluded_for_unnamed_crop_pixels(store, RUN).excluded_row_count == 0
    out = _mask_export(store, tmp_path / "out.zarr")
    assert np.asarray(_open(out)["source_index/source_roi_idx"][:]).tolist() == list(range(ROWS))
    # A row that becomes a fallback row afterwards is a row the seed seeded: refused, not left out.
    fx.mark_fallback_rows(store, [2], bind=False)
    with pytest.raises(sv.SeedValidityError, match=r"wrote rows \[\] \(0 of 5\).*now leaves out rows \[2\]"):
        sv.refined_run_row_validity(store, RUN)


def test_an_assembled_run_is_held_to_the_seed_of_its_component_sources(tmp_path: Path) -> None:
    from tests.unit.fisheye.test_assemble_refined_subject_masks_seed_validity import (
        _assemble, _older_reviewed_body_run)

    store = _reviewed_hybrid(tmp_path)
    _older_reviewed_body_run(store)
    _assemble(store)
    record = _open(store)["refined_subject_masks_runs/assembled_001"].attrs["seed_validity"]
    assert record["source_stage"] == "assembly"
    assert not sv.refined_run_row_validity(store, "assembled_001")[UNNAMED].any()
    _lose_pixel_verification(_open(store, "r+")[CROP])
    with pytest.raises(sv.SeedValidityError, match="changed since the seed was written") as raised:
        sv.refined_run_row_validity(store, "assembled_001")
    assert "refined_subject_masks_runs/assembled_001 was made from mask seed subject_mask_runs/seed_001" in str(
        raised.value)


def _remove(store: Path, path: str) -> None:
    import shutil

    shutil.rmtree(store / path)


GONE = {
    "seed run removed": ("subject_mask_runs/seed_001",
                         "its seed run subject_mask_runs/seed_001 is no longer in the store"),
    "seed without its reason array": ("subject_mask_runs/seed_001/seed_reason_code",
                                      "its seed run subject_mask_runs/seed_001 stores no seed_reason_code"),
}


@pytest.mark.parametrize("name", sorted(GONE))
def test_a_v4_made_run_whose_seed_record_can_no_longer_be_read_is_refused(tmp_path: Path, name: str) -> None:
    """The seed held the only record of which rows were unnamed when it was written.

    (Until the guard owner's review this test was
    ``test_a_seeded_run_whose_seed_run_is_gone_is_not_checked``: with the seed
    run removed it asserted that the exclusion was returned as the crop run
    gives it, rows [1, 3], without a check. That left a v4 run whose seed is
    gone and whose crop run lost its evidence exported whole.)
    """

    path, missing = GONE[name]
    store = _reviewed_hybrid(tmp_path)
    _unseeded_editable(store)
    _approve_all(store, "refined_older")
    _remove(store, path)
    for refuse in (
        lambda: sv.refined_run_rows_excluded_for_unnamed_crop_pixels(store, RUN),
        lambda: sv.refined_run_row_validity(store, RUN),
    ):
        with pytest.raises(sv.SeedValidityError, match="cannot be checked against it") as raised:
            refuse()
        message = str(raised.value)
        assert message.startswith(
            f"refined_subject_masks_runs/{RUN} comes from a promptable_subject_mask_seed_v4 mask seed but {missing}: ")
        assert f"crop run crop_runs/{fx.CROP_RUN}" in message
    with pytest.raises(ValueError, match="cannot be checked against it") as raised:
        _mask_export(store, tmp_path / "out.zarr")
    assert f"rec_training.zarr: {REFINED} comes from a promptable_subject_mask_seed_v4 mask seed" in str(raised.value)
    # A run on the same crop run that was never seeded names no seed: as before.
    assert np.flatnonzero(sv.refined_run_rows_excluded_for_unnamed_crop_pixels(store, "refined_older").excluded_rows
                          ).tolist() == UNNAMED


def test_a_seed_made_run_that_is_not_v4_made_keeps_its_result_when_its_seed_is_gone(tmp_path: Path) -> None:
    """A seed that is not a v4 seed never wrote the reason, so there is nothing to compare: unchanged."""

    store = _reviewed_hybrid(tmp_path)
    _make_v3(store)
    before = sv.refined_run_row_validity(store, RUN)
    assert not sv._made_from_a_seed_named_by_row(_open(store)[REFINED], LABELS_LR)
    _remove(store, "subject_mask_runs/seed_001")
    exclusion = sv.refined_run_rows_excluded_for_unnamed_crop_pixels(store, RUN)
    assert np.flatnonzero(exclusion.excluded_rows).tolist() == UNNAMED and exclusion.resolved
    np.testing.assert_array_equal(sv.refined_run_row_validity(store, RUN), before)
    out = _mask_export(store, tmp_path / "out.zarr")
    assert np.asarray(_open(out)["source_index/source_roi_idx"][:]).tolist() == NAMED


def test_an_assembled_run_with_one_of_its_seeds_gone_is_refused(tmp_path: Path) -> None:
    from tests.unit.fisheye.test_assemble_refined_subject_masks_seed_validity import (
        _assemble, _older_reviewed_body_run)

    store = _reviewed_hybrid(tmp_path)
    _older_reviewed_body_run(store)
    _assemble(store)  # body from a run that was never seeded, eyes and bladder from the v4 editable run
    assert not sv.refined_run_row_validity(store, "assembled_001")[UNNAMED].any()
    _remove(store, "subject_mask_runs/seed_001")
    with pytest.raises(sv.SeedValidityError, match="cannot be checked against it") as raised:
        sv.refined_run_row_validity(store, "assembled_001")
    assert str(raised.value).startswith(
        "refined_subject_masks_runs/assembled_001 comes from a promptable_subject_mask_seed_v4 mask seed but "
        "its seed run subject_mask_runs/seed_001 is no longer in the store: ")


def test_a_v4_seed_run_that_lost_its_reason_array_is_refused(tmp_path: Path) -> None:
    store = _reviewed_hybrid(tmp_path)
    _remove(store, "subject_mask_runs/seed_001/seed_reason_code")
    seed_label = "subject_mask_runs/seed_001"
    with pytest.raises(sv.SeedValidityError, match="cannot be checked against it") as raised:
        sv.rows_excluded_for_unnamed_crop_pixels(
            _open(store)[seed_label], stage_group="subject_mask_runs", mask_labels=LABELS_LR, rows=ROWS,
            label=seed_label)
    assert str(raised.value).startswith(
        f"{seed_label} comes from a promptable_subject_mask_seed_v4 mask seed but it stores no seed_reason_code: ")
    # A subject run that is not a seed stores no reasons either, and is not a v4 seed: as before.
    _unseeded_editable(store)
    older = sv.rows_excluded_for_unnamed_crop_pixels(
        _open(store)["subject_mask_runs/older_001"], stage_group="subject_mask_runs", mask_labels=LABELS_LR,
        rows=ROWS, label="subject_mask_runs/older_001")
    assert np.flatnonzero(older.excluded_rows).tolist() == UNNAMED


# --- a never-seeded run with excluded rows is described as what it is (PR #714 review, S4) --


def test_the_keypoint_from_masks_plan_says_why_an_excluded_row_of_a_never_seeded_run_is_unsupervised(
    tmp_path: Path,
) -> None:
    """It said "these seed rows were left empty by the model", of a run that has no seed."""

    from fisheye.training import native_mask_tail_review as native

    store = _hybrid_seeded(tmp_path)
    _editable(store)
    _unseeded_editable(store)
    root = _open(store)
    older = root["refined_subject_masks_runs/refined_older"]
    with pytest.raises(ValueError, match="Partially supervised mask rows are not accepted") as raised:
        native._mask_supervision(older, LABELS_LR, ROWS)
    message = str(raised.value)
    assert f"{len(UNNAMED)} of {ROWS} rows (first rows {UNNAMED}) lie on crop rows whose pixels have no named " \
           f"format (crop run {fx.CROP_RUN}; {FALLBACK}: {len(UNNAMED)})" in message
    assert "seed rows" not in message and "left empty by the model" not in message
    assert "--keep-partially-supervised-rows" in message
    # With the option the rows stay, unsupervised, and the record says which rule left them so.
    supervised, record = native._mask_supervision(older, LABELS_LR, ROWS, keep_partial=True)
    assert not supervised[UNNAMED].any() and supervised[NAMED].all()
    assert record["rule"] == "crop_rows_with_unnamed_pixels_excluded"

    # A seeded run on the same crop run: the excluded rows and the rows the model left empty are
    # told apart, each for what it is.
    seeded = root[REFINED]
    with pytest.raises(ValueError, match="Partially supervised mask rows are not accepted") as raised:
        native._mask_supervision(seeded, LABELS_LR, ROWS)
    message = str(raised.value)
    assert "lie on crop rows whose pixels have no named format" in message
    assert "these seed rows were left empty by the model and nobody drew and applied them" in message
    listed = message.split("(component: first rows) ")[1]
    assert not any(f"{row}" in listed.split(" (pass")[0].replace(str(ROWS), "") for row in UNNAMED), listed


def test_the_keypoint_from_masks_plan_keeps_its_message_for_a_seeded_run_without_excluded_rows(
    tmp_path: Path,
) -> None:
    from fisheye.training import native_mask_tail_review as native
    from tests.unit.fisheye.test_export_subject_mask_seed_validity import _seeded_store

    store = _seeded_store(tmp_path)
    _editable(store)
    seeded = _open(store)[REFINED]
    with pytest.raises(ValueError) as raised:
        native._mask_supervision(seeded, LABELS_LR, ROWS)
    assert str(raised.value).startswith(
        "Partially supervised mask rows are not accepted: these seed rows were left empty by the model "
        "and nobody drew and applied them (component: first rows) {")
    assert "no named format" not in str(raised.value)


# --- what changes for stores that already have excluded rows (for the PR description) ------


def test_a_selection_recorded_before_the_rows_were_left_out_does_not_reproduce(tmp_path: Path) -> None:
    """On a store with excluded rows the recorded selection moves: its rows, its digest and its splits.

    Before this change the export recorded every row of the run ([0..4]) with
    the split of five rows. Now it records the rows that remain ([0, 2, 4])
    with the split of three rows, so the digest differs and a remaining row
    can be in another split. A selection receipt recorded earlier for such a
    store is not reproduced by a new export.
    """

    from fisheye.shared.training_selection_digest import training_selection_digest
    from fisheye.shared.training_zarr_helpers import make_split_indices

    store = _reviewed_hybrid(tmp_path)
    out = tmp_path / "out.zarr"
    mask_export.export_merged_subject_mask_training_zarr(
        store, out, run_name="export_run", source_stage_group="refined_subject_masks_runs", subject_run=RUN,
        subject_label_schema="subject_v1_lr", record_source_selection=True,
    )
    (selection,) = _training_export(out)[EXPORT_SOURCE_DIGESTS_KEY]
    (now,) = selection["coverage"]["runs"]
    assert now["rows"] == NAMED

    # What the export recorded before: every row, split as five rows with the same ratios and seed.
    train, val, test = make_split_indices(ROWS, train_ratio=0.8, val_ratio=0.2, test_ratio=0.0, seed=123)
    before_splits = {name: sorted(int(row) for row in rows)
                     for name, rows in (("train", train), ("val", val), ("test", test)) if len(rows)}
    before = training_selection_digest(
        store, dataset_id="rec_seed", target_label_schema_id="subject_v1_lr",
        runs=[{"refined_run": RUN, "rows": list(range(ROWS)), "splits": before_splits}])
    assert before["tree_sha256"] != selection["tree_sha256"]
    split_before = {row: name for name, rows in before_splits.items() for row in rows}
    split_now = {row: name for name, rows in now["splits"].items() for row in rows}
    moved = {row: (split_before[row], split_now[row]) for row in NAMED if split_before[row] != split_now[row]}
    assert moved == {2: ("train", "val")}


def test_the_seed_method_that_is_refused_is_exactly_v4_and_a_later_method_is_not(tmp_path: Path) -> None:
    """The refusals for a seed-made run test the method name ``promptable_subject_mask_seed_v4``.

    A seed written under a later method name (a v5) is not recognised by that
    test until the constant is updated. Where that matters: a crop run that
    cannot be resolved, and a seed record that is gone, are refused only for
    a run the test recognises, so a v5 run keeps its result there. Where it
    does not: a hybrid crop run the reader refuses stops every mask run, and
    the check against the seed's own unnamed rows does not test the method.
    """

    from tests.unit.fisheye.test_row_validity_excludes_unnamed_crop_rows import _strip_crop_run

    assert sv.SEED_METHOD_NAMED_BY_ROW == "promptable_subject_mask_seed_v4"
    later = "promptable_subject_mask_seed_v5"

    def as_a_later_method(store: Path) -> None:
        root = _open(store, "r+")
        root["subject_mask_runs/seed_001"].attrs["method"] = later
        editable = root[REFINED]
        record = dict(editable.attrs["seed_validity"])
        record["source_method"] = later
        editable.attrs["seed_validity"] = record
        if editable.attrs.get("source_subject_mask_method") == sv.SEED_METHOD_NAMED_BY_ROW:
            editable.attrs["source_subject_mask_method"] = later
        for name in LABELS_LR:
            try:
                provenance = root[f"{REFINED}/components/{name}/provenance"]
            except KeyError:
                continue
            if provenance.attrs.get("source_method") == sv.SEED_METHOD_NAMED_BY_ROW:
                provenance.attrs["source_method"] = later
        assert not sv._made_from_a_seed_named_by_row(_open(store)[REFINED], LABELS_LR)

    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir(), (tmp_path / "c").mkdir()
    # Judged: the fallback rows are excluded whatever the method is called.
    store = _reviewed_hybrid(tmp_path / "a")
    as_a_later_method(store)
    assert not sv.refined_run_row_validity(store, RUN)[UNNAMED].any()
    # Its crop run cannot be resolved: a v4 run is refused, this one keeps its result.
    _strip_crop_run(store, "refined_subject_masks_runs", RUN)
    exclusion = sv.refined_run_rows_excluded_for_unnamed_crop_pixels(store, RUN)
    assert exclusion.excluded_row_count == 0 and not exclusion.resolved
    assert "no source_crop_run attribute" in exclusion.not_resolved_reason
    # Its seed record is gone: a v4 run is refused, this one is not checked.
    store = _reviewed_hybrid(tmp_path / "b")
    as_a_later_method(store)
    _remove(store, "subject_mask_runs/seed_001")
    assert np.flatnonzero(sv.refined_run_rows_excluded_for_unnamed_crop_pixels(store, RUN).excluded_rows
                          ).tolist() == UNNAMED
    # The reader refuses its hybrid crop run: refused like every mask run on it, by the other message.
    store = _reviewed_hybrid(tmp_path / "c")
    as_a_later_method(store)
    _refuse(store, CROP, "run_manifest of another schema")
    with pytest.raises(sv.SeedValidityError, match="can hold rows cut from the full frame") as raised:
        sv.refined_run_row_validity(store, RUN)
    assert "promptable_subject_mask_seed_v4" not in str(raised.value)
    # The crop run loses a piece of evidence instead: the seed's own record still stops it.
    del _open(store, "r+")[CROP].attrs["run_manifest"]
    _lose_pixel_verification(_open(store, "r+")[CROP])
    with pytest.raises(sv.SeedValidityError, match="changed since the seed was written"):
        sv.refined_run_row_validity(store, RUN)


# --- the mask task planner: the rows no task offers ---------------------------------------


def _plan_mask_tasks(store: Path, out: Path, name: str, *extra: str) -> tuple[dict, list[dict]]:
    import contextlib
    import io

    from fisheye.labeling.selection import __main__ as planner

    out.mkdir(parents=True, exist_ok=True)
    record, tasks = out / f"{name}.selection.json", out / f"{name}.tasks.json"
    with contextlib.redirect_stdout(io.StringIO()) as buffer:
        assert planner.main([
            "plan-masks", "--source", str(store), "--component", "subject_body", "--count", str(ROWS),
            "--no-swim-bouts", "--output", str(record), "--tasks-output", str(tasks), *extra,
        ]) == 0
    return json.loads(buffer.getvalue()), json.loads(tasks.read_text())["tasks"]


def _never_seeded_complete(store: Path) -> None:
    """``older_001`` / ``refined_older``: never seeded, and complete as the planner requires of a subject run."""

    _unseeded_editable(store)
    root = _open(store, "r+")
    seed, older = root["subject_mask_runs/seed_001"], root["subject_mask_runs/older_001"]
    older.attrs.update({key: value for key, value in seed.attrs.items() if key.startswith("palette_run")})
    older.attrs["palette_run_name"] = "older_001"


def test_the_mask_task_planner_leaves_out_the_excluded_rows_of_a_never_seeded_run(tmp_path: Path) -> None:
    """It took the rows to leave out from seed reasons only: none for a run that was never seeded.

    Those rows then went into the tasks, and with ``--split-empty-seed`` into
    the priority "draw missing" task, for masks the export leaves out. The
    planner now asks ``mask_rows_no_task_offers``, the function the labeling
    review coverage uses.
    """

    store = _hybrid_seeded(tmp_path)
    _never_seeded_complete(store)  # never seeded, on a crop run with fallback rows
    from fisheye.segmentation.subject_mask_seed_validation import rows_without_named_crop_pixels

    root = _open(store)
    assert rows_without_named_crop_pixels(root, "refined_older") == []  # no seed reasons to read
    excluded = sv.refined_run_rows_excluded_for_unnamed_crop_pixels(store, "refined_older")
    assert np.flatnonzero(excluded.excluded_rows).tolist() == UNNAMED

    for name, extra in (
        ("editable", ("--subject-run", "older_001", "--refined-run", "refined_older")),
        ("split_empty_seed", ("--subject-run", "older_001", "--refined-run", "refined_older",
                              "--split-empty-seed")),
        ("no_refined_run", ("--subject-run", "older_001")),
        ("two_tasks", ("--subject-run", "older_001", "--refined-run", "refined_older", "--tasks", "2")),
    ):
        summary, tasks = _plan_mask_tasks(store, tmp_path / "plans", name, *extra)
        assert summary["rows_without_named_crop_pixels"] == UNNAMED, name
        assert sorted(row for task in tasks for row in task["scope"]["target_roi_indices"]) == NAMED, name
        assert not summary["empty_seed_rows"], name  # nothing for a "draw missing" task
        for task in tasks:
            # Said in the note, without speaking of a model that never ran on this run.
            assert "no named format" in task["notes"] and str(UNNAMED) in task["notes"], name
            assert "could not be exported" in task["notes"] and "model" not in task["notes"], name


def test_the_mask_task_planner_treats_a_seeded_run_and_a_run_without_excluded_rows_as_before(
    tmp_path: Path,
) -> None:
    # A seeded run: the same rows, with the note that speaks of the model's result.
    (tmp_path / "seeded").mkdir()
    seeded = _hybrid_seeded(tmp_path / "seeded")
    _editable(seeded)
    summary, tasks = _plan_mask_tasks(seeded, tmp_path / "plans", "seeded", "--subject-run", "seed_001",
                                      "--refined-run", RUN, "--split-empty-seed")
    assert summary["rows_without_named_crop_pixels"] == UNNAMED
    assert not set(summary["empty_seed_rows"]) & set(UNNAMED)
    assert sorted(row for task in tasks for row in task["scope"]["target_roi_indices"]) == NAMED
    assert all("result for them was discarded" in task["notes"] for task in tasks)
    # A never-seeded run on a crop run that names every row: every row, no note.
    (tmp_path / "plain").mkdir()
    plain = _hybrid_store(tmp_path / "plain" / "rec_training.zarr", unnamed=[])
    _seed(plain, tmp_path / "plain", **_sealed(unnamed=[]))
    _never_seeded_complete(plain)
    summary, tasks = _plan_mask_tasks(plain, tmp_path / "plans", "plain", "--subject-run", "older_001",
                                      "--refined-run", "refined_older")
    assert summary["rows_without_named_crop_pixels"] == []
    assert sorted(row for task in tasks for row in task["scope"]["target_roi_indices"]) == list(range(ROWS))
    assert all("no named format" not in (task.get("notes") or "") for task in tasks)


def test_the_rows_no_task_offers_say_what_named_them(tmp_path: Path) -> None:
    store = _hybrid_seeded(tmp_path)
    _editable(store)
    _never_seeded_complete(store)
    root = _open(store)
    # Made from a seed: the seed and the crop run name the same rows.
    seeded = sv.mask_rows_no_task_offers(root, refined_run=RUN, subject_run="seed_001")
    assert seeded.run == f"refined_subject_masks_runs/{RUN}"
    assert list(seeded.rows) == list(seeded.named_by_seed) == list(seeded.excluded_by_crop_run) == UNNAMED
    # The seed run itself, when no editable run is named or the one named is not there.
    for refined in (None, "not_in_the_store"):
        seed = sv.mask_rows_no_task_offers(root, refined_run=refined, subject_run="seed_001")
        assert seed.run == "subject_mask_runs/seed_001"
        assert list(seed.rows) == list(seed.named_by_seed) == UNNAMED
    # Never seeded: only the crop run names them.
    older = sv.mask_rows_no_task_offers(root, refined_run="refined_older")
    assert list(older.rows) == list(older.excluded_by_crop_run) == UNNAMED and older.named_by_seed == ()
    # Neither run in the store: no row, no run.
    nothing = sv.mask_rows_no_task_offers(root, refined_run="absent", subject_run="absent_too")
    assert nothing.rows == () and nothing.run is None
    # These are exactly the rows row validity gives no valid component.
    # Row validity gives these rows no valid component.
    assert not sv.refined_run_row_validity(store, "refined_older")[UNNAMED].any()


def test_the_planner_stops_where_row_validity_refuses_with_or_without_split_empty_seed(tmp_path: Path) -> None:
    """The planner asks the crop run for every plan with tasks, so a refusal stops every such plan.

    Before, only ``--split-empty-seed`` read row validity; without it the
    planner read seed reasons alone and planned tasks for a run whose masks
    the export refuses. It now raises the refusal either way: for any mask
    run whose acquisition-hybrid crop run the reader refuses, and for a
    v4-made run whose crop run cannot be resolved, no longer agrees with its
    seed, or whose seed record is gone. A run that is not v4-made on a
    refused crop run that cannot be named by row is planned as before.
    """

    store = _hybrid_seeded(tmp_path)
    _editable(store)
    _never_seeded_complete(store)
    _refuse(store, CROP, "run_manifest of another schema")  # a hybrid crop run the reader refuses
    seeded = ("--subject-run", "seed_001", "--refined-run", RUN)
    never_seeded = ("--subject-run", "older_001", "--refined-run", "refined_older")
    plans = tmp_path / "plans"
    for tag, extra in (("plain", ()), ("split", ("--split-empty-seed",))):
        with pytest.raises(sv.SeedValidityError, match="comes from a promptable_subject_mask_seed_v4 mask seed"):
            _plan_mask_tasks(store, plans, f"seeded_{tag}", *seeded, *extra)
        with pytest.raises(sv.SeedValidityError, match="can hold rows cut from the full frame"):
            _plan_mask_tasks(store, plans, f"older_{tag}", *never_seeded, *extra)
    # The crop run is no longer of that kind (and still refused): the never-seeded run is planned,
    # its naming "not judged"; the v4-made run still stops.
    crop = _open(store, "r+")[CROP]
    del crop.attrs["training_materialization_provider"]
    assert not crop_run_can_be_named_by_row(_open(store)[CROP])
    for tag, extra in (("plain", ()), ("split", ("--split-empty-seed",))):
        summary, tasks = _plan_mask_tasks(store, plans, f"older_{tag}_again", *never_seeded, *extra)
        assert summary["rows_without_named_crop_pixels"] == []
        assert sorted(row for task in tasks for row in task["scope"]["target_roi_indices"]) == list(range(ROWS))
        with pytest.raises(sv.SeedValidityError, match="comes from a promptable_subject_mask_seed_v4 mask seed"):
            _plan_mask_tasks(store, plans, f"seeded_{tag}_again", *seeded, *extra)


# --- a refused crop run that can hold full-frame rows stops the mask export (2026-12-31) ----

FULL_FRAME_ROWS = "A crop run of this kind can hold rows cut from the full frame"


def _never_seeded_on_a_hybrid_crop_run(tmp_path: Path, *, unnamed=UNNAMED) -> Path:
    """A reviewed, approved run that was never seeded (``refined_older``) on an acquisition-hybrid crop run."""

    store = _hybrid_store(tmp_path / "rec_training.zarr", unnamed=[])
    _seed(store, tmp_path, **_sealed(unnamed=[]))  # only to give the fixture masks to copy
    if unnamed:
        fx.mark_fallback_rows(store, unnamed)
    root = _open(store, "r+")
    root.attrs.update({"dataset_id": "rec_plain", "session_uuid": "rec_plain"})
    if "bbox_norm_coords" not in root[CROP]:
        root[CROP].create_array("bbox_norm_coords", data=np.zeros((ROWS, 4), dtype=np.float32))
    _unseeded_editable(store)
    _approve_all(store, "refined_older")
    assert crop_run_can_be_named_by_row(_open(store)[CROP])
    return store


def _stamp_a_whole_run_contract(crop) -> None:
    crop.attrs["roi_pixel_contract_name"] = "orange_mono_pynvvc_luma_uint8_v1"


def _a_pixel_source_code_too_few(crop) -> None:
    del crop["pixel_source_codes"]
    crop.create_array("pixel_source_codes", data=np.zeros((ROWS - 1,), dtype=np.uint8))


# (what is done to the hybrid crop run, fallback rows, the reader's refusal)
HYBRID_REFUSALS = {
    "run_manifest of another schema, fallback rows": (
        lambda crop: crop.attrs.update({"run_manifest": run_manifest_of_another_schema(fx.CROP_RUN)}),
        UNNAMED, OTHER_SCHEMA_MANIFEST_REFUSAL),
    "run_manifest of another schema, no fallback row": (
        lambda crop: crop.attrs.update({"run_manifest": run_manifest_of_another_schema(fx.CROP_RUN)}),
        [], OTHER_SCHEMA_MANIFEST_REFUSAL),
    "whole-run contract its evidence does not establish, fallback rows 1 and 3": (
        _stamp_a_whole_run_contract, [1, 3],
        "Acquisition-hybrid training crop run declares a pixel contract its evidence does not establish"),
    "row arrays of different lengths": (
        _a_pixel_source_code_too_few, UNNAMED, f"Crop run '{fx.CROP_RUN}' per-row arrays differ in length"),
}


@pytest.mark.parametrize("name", sorted(HYBRID_REFUSALS))
def test_a_never_seeded_run_on_a_refused_hybrid_crop_run_is_refused_and_nothing_is_written(
    tmp_path: Path, name: str
) -> None:
    """Maintainer decision 2026-12-31: the mask export waits until the crop run's metadata is repaired.

    Before it such a run was "not judged": every row exported, the fallback
    rows included, with only a note in the set.
    """

    edit, unnamed, text = HYBRID_REFUSALS[name]
    store = _never_seeded_on_a_hybrid_crop_run(tmp_path, unnamed=unnamed)
    edit(_open(store, "r+")[CROP])
    with pytest.raises(CropRunDeclaredStateRefusal) as from_reader:
        crop_run_rows_excluded_for_unnamed_pixels(_open(store)[CROP], run_id=fx.CROP_RUN)
    reason = str(from_reader.value)
    assert reason.startswith(text)

    expected = (
        f"refined_subject_masks_runs/refined_older: the pixel naming of its crop run crop_runs/{fx.CROP_RUN} "
        f"cannot be judged ({reason}). A crop run of this kind can hold rows cut from the full frame, and "
        "while the reader refuses the run they cannot be told from the others; the crop run's metadata must "
        "be repaired before its masks are exported"
    )
    group = _open(store)["refined_subject_masks_runs/refined_older"]
    kwargs = dict(stage_group="refined_subject_masks_runs", mask_labels=LABELS_LR, rows=ROWS,
                  label="refined_subject_masks_runs/refined_older")
    for refuse in (
        lambda: sv.refined_run_row_validity(store, "refined_older"),
        lambda: sv.refined_run_rows_excluded_for_unnamed_crop_pixels(store, "refined_older"),
        lambda: sv.training_row_validity(group, **kwargs),
        lambda: sv.training_row_validity_detail(group, **kwargs),
    ):
        with pytest.raises(sv.SeedValidityError) as raised:
            refuse()
        assert str(raised.value) == expected
        assert isinstance(raised.value.__cause__, CropRunDeclaredStateRefusal)
    # The subject run it was made from, likewise.
    with pytest.raises(sv.SeedValidityError, match=FULL_FRAME_ROWS):
        sv.training_row_validity(
            _open(store)["subject_mask_runs/older_001"], stage_group="subject_mask_runs", mask_labels=LABELS_LR,
            rows=ROWS, label="subject_mask_runs/older_001")
    # The keypoint-from-masks plan: the refusal is about the crop run. This run was never made
    # from a seed, and the message does not say it was.
    from fisheye.training import native_mask_tail_review as native

    for keep_partial in (False, True):
        with pytest.raises(ValueError) as raised:
            native._mask_supervision(group, LABELS_LR, ROWS, keep_partial=keep_partial)
        assert not isinstance(raised.value, sv.SeedValidityError)
        assert str(raised.value) == (
            "The pixel naming of the mask run's crop run cannot be judged, so the rows whose crop pixels have "
            "no named format cannot be told from the others and no version is made from this run until the "
            f"crop run's metadata is repaired ({expected})")
        assert "seed" not in str(raised.value).replace(expected, "")
    # The export: its usual error, naming the store, the run, the crop run and the reader's reason.
    out = tmp_path / "out.zarr"
    with pytest.raises(ValueError, match=FULL_FRAME_ROWS) as raised:
        _mask_export(store, out, run="refined_older")
    message = str(raised.value)
    assert message.startswith("rec_training.zarr: refined_subject_masks_runs/refined_older: the pixel naming of "
                              f"its crop run crop_runs/{fx.CROP_RUN} cannot be judged ({reason}).")
    assert not (out / "zarr.json").exists() or "training_export" not in dict(_open(out).attrs)
    with pytest.raises(ValueError, match=FULL_FRAME_ROWS):
        mask_export.export_merged_subject_mask_training_zarr(
            store, tmp_path / "selection.zarr", run_name="export_run",
            source_stage_group="refined_subject_masks_runs", subject_run="refined_older",
            subject_label_schema="subject_v1_lr", record_source_selection=True)


def test_row_arrays_of_different_lengths_on_a_crop_run_that_cannot_be_named_by_row_are_not_judged(
    tmp_path: Path,
) -> None:
    """Such a crop run can never have an excluded row, so the export is made as on main, with the record."""

    store = _plain_reviewed(tmp_path / "plain.zarr")
    before = _plain_export(store, tmp_path / "before.zarr")
    crop = _open(store, "r+")[PLAIN_CROP]
    assert not crop_run_can_be_named_by_row(crop)
    crop.create_array("roi_coordinates_full", data=np.zeros((5, 2), dtype=np.int32))  # four crops, five windows
    with pytest.raises(CropRunDeclaredStateRefusal, match="per-row arrays differ in length") as from_reader:
        crop_run_rows_excluded_for_unnamed_pixels(_open(store)[PLAIN_CROP], run_id="crop_001")
    assert sv.refined_run_row_validity(store, "refined_subject_masks_001") is None
    out = _plain_export(store, tmp_path / "out.zarr")
    assert _content(out) == _content(before)
    (record,) = _training_export(out)[NOT_JUDGED_KEY]
    assert record["reason"] == str(from_reader.value)


def test_when_the_question_itself_is_refused_the_run_is_refused_not_left_unjudged(
    tmp_path: Path, monkeypatch
) -> None:
    """Never "not judged" on uncertainty; and an error that is not a refusal of the run is raised as it is."""

    from fisheye.shared.zarr import crop_consumer

    store = _plain_reviewed(tmp_path / "plain.zarr")
    reason = _refuse(store, PLAIN_CROP, "crop-video contract of another shape")
    exclusion = sv.refined_run_rows_excluded_for_unnamed_crop_pixels(store, "refined_subject_masks_001")
    assert exclusion.not_judged_reason == reason  # the question is answered: it cannot be named by row

    def refused(*_args, **_kwargs):
        raise CropRunDeclaredStateRefusal("the provider attribute cannot be read as a provider")

    with monkeypatch.context() as patched:
        patched.setattr(crop_consumer, "crop_run_can_be_named_by_row", refused)
        with pytest.raises(sv.SeedValidityError, match=FULL_FRAME_ROWS) as raised:
            sv.refined_run_row_validity(store, "refined_subject_masks_001")
        assert reason in str(raised.value)
        with pytest.raises(ValueError, match=FULL_FRAME_ROWS):
            _plain_export(store, tmp_path / "out.zarr")

    def broken(*_args, **_kwargs):
        raise OSError("the attributes cannot be read")

    with monkeypatch.context() as patched:
        patched.setattr(crop_consumer, "crop_run_can_be_named_by_row", broken)
        with pytest.raises(OSError, match="the attributes cannot be read"):
            sv.refined_run_row_validity(store, "refined_subject_masks_001")


def test_the_question_reads_one_attribute_and_can_be_asked_of_a_run_the_reader_refuses(tmp_path: Path) -> None:
    """``crop_run_can_be_named_by_row`` looks at ``training_materialization_provider`` and nothing else.

    So it answers for a run whose manifest is invalid (the real Batman
    2026-07-21 runs: the reader refuses them, and they are hybrid runs).
    """

    store = _never_seeded_on_a_hybrid_crop_run(tmp_path)
    crop = _open(store, "r+")[CROP]
    crop.attrs["run_manifest"] = run_manifest_of_another_schema(fx.CROP_RUN)
    _a_pixel_source_code_too_few(crop)
    log = sd.SourceReadLog()
    assert crop_run_can_be_named_by_row(_open(store)[CROP], reads=log.view(prefix=CROP)) is True
    assert [(e["path"], e["name"], e["value"]) for e in log.attributes("labels")] == [
        (CROP, "training_materialization_provider", "sampled_acquisition_crop_video_hybrid")]
    assert log.arrays() == {} and log.absent("labels") == []


def test_the_two_exports_agree_on_a_refused_hybrid_crop_run(tmp_path: Path, monkeypatch) -> None:
    """Neither exports from it. The keypoint export raises the reader's own refusal, unwrapped."""

    built, manifest = _keypoint_source(tmp_path, monkeypatch, success=[True, True, True])
    crop = _open(built.store, "r+")[f"crop_runs/{built.crop_run}"]
    _stamp_a_whole_run_contract(crop)  # a whole-run name on a run with fallback rows
    with pytest.raises(CropRunDeclaredStateRefusal, match="its evidence does not establish"):
        _keypoint_export(tmp_path, manifest)
    del crop.attrs["roi_pixel_contract_name"]
    crop.attrs["run_manifest"] = run_manifest_of_another_schema(built.crop_run)
    with pytest.raises(CropRunDeclaredStateRefusal, match="Invalid crop run_manifest"):
        _keypoint_export(tmp_path, manifest)


# --- the rule name a reader records for a mask run's validity (for readers outside the export) --


def test_the_rule_name_of_a_never_seeded_run_with_and_without_excluded_rows(tmp_path: Path) -> None:
    """Pinned for the readers that record a rule beside a mask run's validity (not changed here).

    The call, for a reader that has a store (or its root), a refined run and
    a component: ``_rule_name`` below. For a run that was never seeded,
    ``export_rule`` gives ``crop_rows_with_unnamed_pixels_excluded`` alone
    when rows are excluded, and the seed rule's name
    (``supervised_where_seed_valid_or_edit_applied``) when none is, although
    the run has no seed validity: a reader records that name only when
    ``written`` is not ``None`` or rows are excluded.
    """

    def _rule_name(store_or_root, refined_run: str, component: str):
        root = store_or_root if isinstance(store_or_root, zarr.Group) else _open(store_or_root)
        group = root["refined_subject_masks_runs"][refined_run]
        labels = [str(name) for name in group.attrs["mask_labels"]]
        call = dict(stage_group="refined_subject_masks_runs", mask_labels=labels,
                    rows=int(group["masks_roi"].shape[0]), label=f"refined_subject_masks_runs/{refined_run}")
        detail = sv.training_row_validity_detail(group, **call)
        rule = detail.export_rule(sv.marked_absent_matrix(group, **call))
        column = None if detail.valid is None else detail.valid[:, labels.index(component)]
        return rule, detail, column

    (tmp_path / "excluded").mkdir(), (tmp_path / "none").mkdir()
    # Never seeded, rows excluded: the suffix alone.
    store = _never_seeded_on_a_hybrid_crop_run(tmp_path / "excluded")
    rule, detail, column = _rule_name(store, "refined_older", "eye_left")
    assert rule == "crop_rows_with_unnamed_pixels_excluded" == sv.UNNAMED_CROP_ROWS_EXCLUDED_RULE
    assert detail.written is None and detail.exclusion.excluded_row_count == len(UNNAMED)
    assert np.flatnonzero(~column).tolist() == UNNAMED
    # The same through an open root group.
    assert _rule_name(_open(store), "refined_older", "eye_left")[0] == rule
    # Never seeded, nothing excluded: the seed rule's name, with no validity to record it against.
    store = _never_seeded_on_a_hybrid_crop_run(tmp_path / "none", unnamed=[])
    rule, detail, column = _rule_name(store, "refined_older", "eye_left")
    assert rule == "supervised_where_seed_valid_or_edit_applied" == sv.EXPORT_RULE
    assert detail.written is None and detail.valid is None and column is None
    assert detail.exclusion.excluded_row_count == 0
    # A seeded run on a crop run with fallback rows: the seed rule with the suffix.
    seeded = _reviewed_hybrid(tmp_path)
    rule, detail, _column = _rule_name(seeded, RUN, "eye_left")
    assert rule == "supervised_where_seed_valid_or_edit_applied+crop_rows_with_unnamed_pixels_excluded"
    assert detail.written is not None


# --- a seed that could not write the reason is not held to the rows its crop run leaves out -----


def _v3_reviewed(tmp_path: Path, *, fallback_rows, reason_labels_of_the_v3_writer: bool = False) -> Path:
    """An approved editable run made from a v3 seed, on a hybrid crop run with full-frame rows ``fallback_rows``.

    The v3 writer never looked at how a crop run names its rows: it seeded a
    full-frame row like any other and could not write
    ``crop_pixels_not_named``. So the seed is written while the crop run
    names every row (its reasons hold no such code), is given the shape of
    the v3 runs in the November stores by the seed writer's own test helper
    (``_as_v3_run``: the method, no ``seed_crop_source``), and the editable
    run is made from it. The full-frame rows are marked once the seed has
    that shape and the crop run is bound again: the crop run such a seed was
    written on.

    ``reason_labels_of_the_v3_writer`` also takes code 13 out of the seed's
    recorded reason labels, as the v3 writer wrote them (698a24f95 added the
    code); the helper leaves the v4 map in place.
    """

    from tests.unit.fisheye.test_seed_subject_masks_promptable import _as_v3_run

    store = _hybrid_store(tmp_path / "rec_training.zarr", unnamed=[])
    _seed(store, tmp_path, **_sealed(unnamed=[]))
    _as_v3_run(store)
    root = _open(store, "r+")
    root.attrs.update({"dataset_id": "rec_seed", "session_uuid": "rec_seed"})
    if "bbox_norm_coords" not in root[CROP]:
        root[CROP].create_array("bbox_norm_coords", data=np.zeros((ROWS, 4), dtype=np.float32))
    seed = root["subject_mask_runs/seed_001"]
    if reason_labels_of_the_v3_writer:
        contract = dict(seed.attrs["seed_validity_contract"])
        contract["reason_labels"] = {code: name for code, name in contract["reason_labels"].items() if code != "13"}
        seed.attrs["seed_validity_contract"] = contract
    if fallback_rows:
        fx.mark_fallback_rows(store, fallback_rows)
    _distinct_rows(store)
    _editable(store)
    _approve_all(store)
    root = _open(store)
    seed = root["subject_mask_runs/seed_001"]
    assert seed.attrs["method"] == "promptable_subject_mask_seed_v3" and "seed_crop_source" not in seed.attrs
    assert not (np.asarray(seed["seed_reason_code"][:]) == 13).any()
    assert root[REFINED].attrs["seed_validity"]["source_method"] == "promptable_subject_mask_seed_v3"
    assert not sv._made_from_a_seed_named_by_row(root[REFINED], LABELS_LR)
    return store


def _seed_validity(store: Path) -> np.ndarray:
    return sv.training_row_validity(
        _open(store)["subject_mask_runs/seed_001"], stage_group="subject_mask_runs", mask_labels=LABELS_LR,
        rows=ROWS, label="rec_training.zarr: subject_mask_runs/seed_001")


@pytest.mark.parametrize("reason_labels_of_the_v3_writer", [False, True])
def test_a_v3_seed_on_a_crop_run_with_fallback_rows_exports_the_rows_with_named_pixels(
    tmp_path: Path, reason_labels_of_the_v3_writer: bool
) -> None:
    """A v3 seed holds no ``crop_pixels_not_named`` and never could, so there is nothing to hold the crop run to.

    The crop run's exclusion applies as for a run that was never seeded: the
    rows are left out and recorded. (Comparing the seed's empty set of
    unnamed rows with the crop run's refused this run.)
    """

    store = _v3_reviewed(tmp_path, fallback_rows=UNNAMED,
                         reason_labels_of_the_v3_writer=reason_labels_of_the_v3_writer)
    written = sv.refined_run_row_validity_terms(store, RUN).valid
    assert written[UNNAMED].any()  # the v3 seed seeded its full-frame rows like any other
    exclusion = sv.refined_run_rows_excluded_for_unnamed_crop_pixels(store, RUN)
    assert exclusion.resolved and np.flatnonzero(exclusion.excluded_rows).tolist() == UNNAMED
    valid = sv.refined_run_row_validity(store, RUN)
    assert not valid[UNNAMED].any()
    np.testing.assert_array_equal(valid[NAMED], written[NAMED])
    assert not _seed_validity(store)[UNNAMED].any()  # the seed run itself, the same
    out = _mask_export(store, tmp_path / "out.zarr")
    assert np.asarray(_open(out)["source_index/source_roi_idx"][:]).tolist() == NAMED
    (left_out,) = _training_export(out)[ROWS_LEFT_OUT_FOR_UNNAMED_PIXELS_KEY]
    assert left_out["left_out_rows"] == UNNAMED
    assert _statuses(out) == ["unchanged"]
    # The same rows, and the same record of them, as a run on this crop run that was never seeded.
    _unseeded_editable(store)
    _approve_all(store, "refined_older")
    older = _mask_export(store, tmp_path / "older.zarr", run="refined_older")
    assert np.asarray(_open(older)["source_index/source_roi_idx"][:]).tolist() == NAMED
    (older_left_out,) = _training_export(older)[ROWS_LEFT_OUT_FOR_UNNAMED_PIXELS_KEY]
    differing = {key for key in left_out if left_out[key] != older_left_out.get(key)}
    assert differing <= {"source_run", "run", "mask_run", "rule"}, differing


def test_a_v3_seed_on_a_crop_run_without_fallback_rows_is_as_it_was(tmp_path: Path) -> None:
    store = _v3_reviewed(tmp_path, fallback_rows=[])
    written = sv.refined_run_row_validity_terms(store, RUN).valid
    np.testing.assert_array_equal(sv.refined_run_row_validity(store, RUN), written)
    exclusion = sv.refined_run_rows_excluded_for_unnamed_crop_pixels(store, RUN)
    assert exclusion.resolved and exclusion.excluded_row_count == 0 and exclusion.record() == {}
    assert _seed_validity(store) is not None
    out = _mask_export(store, tmp_path / "out.zarr")
    assert np.asarray(_open(out)["source_index/source_roi_idx"][:]).tolist() == list(range(ROWS))
    assert ROWS_LEFT_OUT_FOR_UNNAMED_PIXELS_KEY not in _training_export(out)
    assert _statuses(out) == ["unchanged"]


def _v3_method_names_only(store: Path) -> None:
    _make_v3(store)  # the seed keeps its seed_crop_source record, row naming included


def _drop_the_crop_source_record(store: Path) -> None:
    del _open(store, "r+")["subject_mask_runs/seed_001"].attrs["seed_crop_source"]


SEEDS_THAT_CAN_HOLD_THE_REASON = {
    "a v4 seed": lambda store: None,
    "a seed that records its crop run's row naming, whatever its method": _v3_method_names_only,
    "a v4 seed whose crop source record is gone": _drop_the_crop_source_record,
}


@pytest.mark.parametrize("name", sorted(SEEDS_THAT_CAN_HOLD_THE_REASON))
def test_a_seed_that_can_hold_the_reason_and_holds_none_is_still_refused_when_its_crop_run_leaves_rows_out(
    tmp_path: Path, name: str
) -> None:
    store = _reviewed_hybrid(tmp_path, unnamed=[])
    SEEDS_THAT_CAN_HOLD_THE_REASON[name](store)
    assert sv.refined_run_rows_excluded_for_unnamed_crop_pixels(store, RUN).excluded_row_count == 0
    fx.mark_fallback_rows(store, [2], bind=False)
    for refuse in (lambda: sv.refined_run_row_validity(store, RUN), lambda: _seed_validity(store),
                   lambda: _mask_export(store, tmp_path / "out.zarr")):
        with pytest.raises(ValueError, match=r"wrote rows \[\] \(0 of 5\).*now leaves out rows \[2\]"):
            refuse()


def test_a_seed_whose_reasons_hold_the_code_is_compared_whatever_it_records_of_itself(tmp_path: Path) -> None:
    """A v3-shaped seed cannot hold the code (its validator refuses one that does); one that does is compared."""

    store = _v3_reviewed(tmp_path, fallback_rows=[])
    reasons = _open(store, "r+")["subject_mask_runs/seed_001/seed_reason_code"]
    reasons[2, :] = 13
    with pytest.raises(sv.SeedValidityError, match=r"wrote rows \[2\] \(1 of 5\).*now leaves out rows \[\]"):
        sv.refined_run_row_validity(store, RUN)


def test_the_layer_that_cannot_import_the_seed_module_uses_its_crop_source_record_and_method(
    tmp_path: Path,
) -> None:
    from fisheye.segmentation import subject_mask_seed_crop_source as crop_source
    from fisheye.segmentation import subject_mask_seed_validation as seed_validation

    assert sv.SEED_CROP_SOURCE_ATTR == crop_source.SEED_CROP_SOURCE_ATTR
    assert sv.SEED_METHOD_NAMED_BY_ROW == seed_validation.SEED_METHOD
    assert sv.SEED_METHOD_NAMED_BY_ROW not in seed_validation.SEED_METHODS_WITHOUT_CROP_SOURCE
    # What the current writer stores: the record, holding the row naming, under that name.
    seed = _open(_hybrid_seeded(tmp_path))["subject_mask_runs/seed_001"]
    assert isinstance(seed.attrs[sv.SEED_CROP_SOURCE_ATTR][sv.SEED_CROP_SOURCE_ROW_NAMING], dict)
    assert seed.attrs[sv.SEED_CROP_SOURCE_ATTR][sv.SEED_CROP_SOURCE_ROW_NAMING]["unnamed_row_count"] == len(UNNAMED)


def test_the_seed_facts_the_comparison_is_decided_on_are_in_the_exports_source_record(tmp_path: Path) -> None:
    store = _reviewed_hybrid(tmp_path)
    out = _mask_export(store, tmp_path / "out.zarr")
    (record,) = _training_export(out)[sd.SOURCE_RUN_DIGESTS_KEY]["sources"]
    facts = {("subject_mask_runs/seed_001", "seed_crop_source"), ("subject_mask_runs/seed_001", "method")}
    # In both parts: the rows left out decide which labels and which images are exported.
    for part in ("labels", "images"):
        assert facts <= {(entry["path"], entry["name"]) for entry in record[part]["attributes"]}, part
    assert _statuses(out) == ["unchanged"]
    # A seed that stops recording how its crop run named its rows reads as changed.
    _drop_the_crop_source_record(store)
    assert _statuses(out) == ["labels_and_images_changed"]


# --- a seed row is unnamed when ANY of its components carries the reason ------------------------


def test_a_row_the_seed_marked_on_one_component_only_is_a_row_it_left_unnamed(tmp_path: Path) -> None:
    """The seed writer puts the reason on every component of such a row, and its validator refuses less.

    Where a stored seed carries it on some components only, the row is taken
    as unnamed (ANY component), the reading that cannot export it as named:
    a crop run that does not leave that row out is refused. Reading it as
    named (ALL components) would agree with that crop run and export the row.
    """

    store = _reviewed_hybrid(tmp_path, unnamed=[])
    reasons = _open(store, "r+")["subject_mask_runs/seed_001/seed_reason_code"]
    reasons[2, 1] = 13
    stored = np.asarray(reasons[:]) == 13
    assert stored.any(axis=1).tolist() != stored.all(axis=1).tolist()
    for refuse in (lambda: sv.refined_run_row_validity(store, RUN), lambda: _seed_validity(store),
                   lambda: _mask_export(store, tmp_path / "out.zarr")):
        with pytest.raises(ValueError, match=r"wrote rows \[2\] \(1 of 5\).*now leaves out rows \[\] \(0 of 5\)"):
            refuse()


def test_a_row_the_seed_marked_on_one_component_only_agrees_with_a_crop_run_that_leaves_it_out(
    tmp_path: Path,
) -> None:
    store = _reviewed_hybrid(tmp_path)
    reasons = _open(store, "r+")["subject_mask_runs/seed_001/seed_reason_code"]
    kept = np.asarray(reasons[:])
    kept[UNNAMED[0], 1:] = 1  # the reason stays on the first component of that row only
    reasons[:] = kept
    exclusion = sv.refined_run_rows_excluded_for_unnamed_crop_pixels(store, RUN)
    assert np.flatnonzero(exclusion.excluded_rows).tolist() == UNNAMED
    assert not sv.refined_run_row_validity(store, RUN)[UNNAMED].any()


# --- a known limit, pinned: a never-seeded run whose crop run loses what names its rows ---------

ROW_EVIDENCE_ARRAYS = ("fallback_reason_codes", "source_crop_meta_row_indices", "source_crop_video_frame_indices",
                       "source_crop_local_frame_ids")


def _lose_the_provider_attribute(crop) -> None:
    del crop.attrs["training_materialization_provider"]


def _lose_every_row_evidence_array(crop) -> None:
    for name in ROW_EVIDENCE_ARRAYS:
        del crop[name]


# (what is removed from the hybrid crop run, whether it can still be named by row, the check's status)
EVIDENCE_LOST_UNDER_A_NEVER_SEEDED_RUN = {
    "the provider attribute": (_lose_the_provider_attribute, False, "labels_and_images_changed"),
    "the pixel_verification attribute": (_lose_pixel_verification, True, "labels_and_images_changed"),
    "every row evidence array": (_lose_every_row_evidence_array, True, "labels_changed"),
    **{f"the {name} array": ((lambda name: lambda crop: crop.__delitem__(name))(name), True, "labels_changed")
       for name in ROW_EVIDENCE_ARRAYS},
}


@pytest.mark.parametrize("name", sorted(EVIDENCE_LOST_UNDER_A_NEVER_SEEDED_RUN))
def test_a_never_seeded_run_exports_its_fallback_rows_once_its_crop_run_loses_what_names_its_rows(
    tmp_path: Path, name: str
) -> None:
    """Not wanted, not closed by this change: docs/training_data_workflow.md, "What this does not cover".

    The crop run's ``pixel_source_codes`` still say rows 1 and 3 were cut
    from the full frame, but without the removed piece the reader names no
    row, so the rule excludes nothing, every row is exported and the set
    records nothing about it. A run made from a seed that could write the
    reason is refused in the same situation
    (test_a_v4_run_whose_crop_run_lost_a_piece_of_evidence_is_refused_not_exported_whole).
    The check command does report the edit against an export made before it.
    """

    from fisheye.shared.zarr.crop_consumer import crop_run_row_pixel_sources

    edit, still_named_by_row, status = EVIDENCE_LOST_UNDER_A_NEVER_SEEDED_RUN[name]
    store = _never_seeded_on_a_hybrid_crop_run(tmp_path)
    before = _mask_export(store, tmp_path / "before.zarr", run="refined_older")
    assert np.asarray(_open(before)["source_index/source_roi_idx"][:]).tolist() == NAMED
    edit(_open(store, "r+")[CROP])
    crop = _open(store)[CROP]
    assert np.flatnonzero(np.asarray(crop["pixel_source_codes"][:]) == 1).tolist() == UNNAMED
    assert crop_run_can_be_named_by_row(crop) is still_named_by_row
    assert crop_run_row_pixel_sources(crop, run_id=fx.CROP_RUN)["named_row_count"] == 0
    assert sv.refined_run_rows_excluded_for_unnamed_crop_pixels(store, "refined_older").excluded_row_count == 0
    after = _mask_export(store, tmp_path / "after.zarr", run="refined_older")
    assert np.asarray(_open(after)["source_index/source_roi_idx"][:]).tolist() == list(range(ROWS))
    training_export = _training_export(after)
    assert ROWS_LEFT_OUT_FOR_UNNAMED_PIXELS_KEY not in training_export and NOT_JUDGED_KEY not in training_export
    # Against the export made before the edit the check says so; the later export has nothing to be held to.
    assert _statuses(before) == [status]
    assert _statuses(after) == ["unchanged"]


def test_a_run_from_a_seed_that_could_not_write_the_reason_has_the_same_limit(tmp_path: Path) -> None:
    store = _v3_reviewed(tmp_path, fallback_rows=UNNAMED)
    before = _mask_export(store, tmp_path / "before.zarr")
    assert np.asarray(_open(before)["source_index/source_roi_idx"][:]).tolist() == NAMED
    _lose_pixel_verification(_open(store, "r+")[CROP])
    after = _mask_export(store, tmp_path / "after.zarr")
    assert np.asarray(_open(after)["source_index/source_roi_idx"][:]).tolist() == list(range(ROWS))
    assert ROWS_LEFT_OUT_FOR_UNNAMED_PIXELS_KEY not in _training_export(after)
    assert _statuses(before) == ["labels_and_images_changed"]
