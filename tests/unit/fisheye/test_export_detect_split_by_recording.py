"""Split by recording in the merged detection export (``--split-strategy by_recording``).

The default split is by frame: frames of one recording land in train and in
val. With the option every frame of a recording, reviewed negatives included,
goes to the split named for its recording. The rule is the mask exporter's
(``fisheye.shared.training_zarr_helpers.split_by_recording``); the box export
requires a val recording where the mask export requires a test recording.

Every test runs the real exporter on stores laid out as
``<recording>/zarr/<store>.zarr``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml
import zarr

from fisheye.diagnostics.prepare_detect_training import DatasetManifest, TrainingManifest
from fisheye.shared import training_export_source_digest as sd
from fisheye.shared import training_zarr_helpers as helpers
from fisheye.shared.zarr.detect_frame_decisions import set_detect_frame_negative
from fisheye.training.zarr_yolo_dataset_loader import ZarrDatasetConfig, create_zarr_dataset
from fisheye.utils import check_training_export_source_digests as check
from fisheye.utils import export_detect_training_zarr as export_mod
from fisheye.utils import export_subject_mask_training_zarr as mask_export_mod
from fisheye.utils.validate_detect_training_zarr import main as validate_main

RUN = "reviewed"
# recording -> (frames, the frame of each box, reviewed-negative frames). Every frame is decided.
RECORDINGS = {
    "recA": (6, [0, 1, 1, 3, 4], [2, 5]),
    "recB": (4, [0, 2, 2], [1, 3]),
    "recC": (5, [0, 1, 2, 3, 4], []),
    "recD": (3, [1], [0, 2]),
    "recE": (7, [0, 2, 4, 6], [1, 3, 5]),
}
FRAMES = {name: spec[0] for name, spec in RECORDINGS.items()}


def _open(path: Path, mode: str = "r") -> zarr.Group:
    return zarr.open_group(str(path), mode=mode, use_consolidated=False)


def _write_source(path: Path, *, key_base: int, n_frames: int, box_frames: list[int], negatives: list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    root = zarr.open_group(str(path), mode="w", zarr_format=3)
    root.attrs.update({"width": 8, "height": 8, "n_frames": n_frames})
    raw = root.create_group("raw_video")
    raw.attrs.update(
        {"pixel_contract_name": "legacy_gray_uint8_v1", "decode_backend": "test", "original_resolution": [8, 8]}
    )
    pixels = np.random.default_rng(key_base).integers(0, 255, size=(n_frames, 8, 8), dtype=np.uint8)
    raw.create_array("images_ds", data=pixels, chunks=(2, 8, 8))
    raw.create_array(
        "original_frame_indices", data=np.arange(100, 100 + n_frames, dtype=np.int64), chunks=(n_frames,)
    )
    parent = root.create_group("refined_detect_runs")
    parent.attrs["latest"] = RUN
    instances = parent.create_group(RUN).create_group("instances")
    count = len(box_frames)
    boxes = np.tile(np.asarray([[0.5, 0.5, 0.2, 0.2]], dtype=np.float32), (count, 1))
    boxes[:, 0] = np.linspace(0.3, 0.7, count, dtype=np.float32)
    instances.create_array("bbox_norm_coords", data=boxes, chunks=(count, 4))
    instances.create_array("frame_indices", data=np.asarray(box_frames, dtype=np.int32), chunks=(count,))
    instances.create_array("source_kind_codes", data=np.full(count, 3, dtype=np.int8), chunks=(count,))
    instances.create_array("manual_edit_flags", data=np.ones(count, dtype=bool), chunks=(count,))
    instances.create_array("refined_row_ids", data=np.arange(10, 10 + count, dtype=np.int64), chunks=(count,))
    instances.create_array("source_detect_row_index", data=np.full(count, -1, dtype=np.int32), chunks=(count,))
    instances.create_array(
        "instance_key", data=np.arange(count, dtype=np.uint64) + np.uint64(key_base), chunks=(count,)
    )
    for frame_index in negatives:
        set_detect_frame_negative(root, source_refined_detect_run=RUN, n_frames=n_frames, frame_index=frame_index)


def _dataset(name: str, store: Path, boxes: int) -> DatasetManifest:
    return DatasetManifest(
        name=name, zarr_path=str(store), dataset_id=name, session_uuid=name, crop_run=None,
        bbox_array_path=f"refined_detect_runs/{RUN}/instances/bbox_norm_coords", detection_source_type="refined",
        detection_source_path=f"refined_detect_runs/{RUN}/instances", includes_interpolated=False,
        input_format="gray", images_ds_shape=[8, 8], total_bboxes=boxes, invalid_bboxes=0,
    )


def _sources(tmp_path: Path, names: list[str], *, stores: dict[str, str] | None = None) -> Path:
    """Write one store per name under ``<recording>/zarr/`` and the manifest that lists them in order.

    ``stores`` maps a name to the recording whose folder holds it (default: the
    name is the recording), so two stores can belong to one recording.
    """

    datasets = []
    for index, name in enumerate(names):
        recording = (stores or {}).get(name, name)
        n_frames, box_frames, negatives = RECORDINGS[name]
        store = tmp_path / "recordings" / recording / "zarr" / f"{name}_training.zarr"
        _write_source(
            store, key_base=10_000 * (index + 1), n_frames=n_frames, box_frames=box_frames, negatives=negatives
        )
        datasets.append(_dataset(name, store, len(box_frames)))
    return _manifest(tmp_path, datasets)


def _manifest(tmp_path: Path, datasets: list[DatasetManifest]) -> Path:
    manifest = TrainingManifest(
        created_at_utc="2026-12-24T00:00:00+00:00", task="detect", source_type="refined", input_format="gray",
        imgsz=[8, 8], datasets=datasets, provenance_policy="warn", set_name="split", set_version=1,
        set_id="detect_split_v001",
    )
    path = tmp_path / "detect.manifest.json"
    path.write_text(json.dumps(manifest.model_dump(mode="json")), encoding="utf-8")
    return path


def _cli(manifest: Path, out_dir: Path, *extra: str) -> Path:
    """Run the exporter's command line; returns the merged Zarr."""

    out = out_dir / "zarr" / "set_merged.zarr"
    code = export_mod.main(
        ["--manifest", str(manifest), "--merge", "--out-dir", str(out_dir), "--out-zarr", str(out), *extra]
    )
    assert code == 0
    return out


def _by_recording(manifest: Path, out_dir: Path, *, val: list[str], test: list[str] = (), extra: tuple = ()) -> Path:
    flags: list[str] = ["--split-strategy", "by_recording"]
    for name in val:
        flags += ["--val-recording", name]
    for name in test:
        flags += ["--test-recording", name]
    return _cli(manifest, out_dir, *flags, *extra)


def _splits(root: zarr.Group) -> dict[str, list[int]]:
    return {
        name: np.asarray(root[f"splits/{name}_indices"][:]).tolist() if f"{name}_indices" in root["splits"] else []
        for name in ("train", "val", "test")
    }


def _rows_of(root: zarr.Group, names: list[str]) -> list[int]:
    """The merged rows that came from the sources of these recordings."""

    paths = [str(value) for value in root["source_index/source_zarr_path"][:]]
    owner = np.asarray(root["source_index/source_dataset_idx"][:])
    wanted = [index for index, path in enumerate(paths) if helpers.recording_of_store(Path(path)) in names]
    return np.nonzero(np.isin(owner, wanted))[0].tolist()


# --- the default split is what it was ---------------------------------------------------


def test_the_default_split_and_its_record_are_what_they_were(tmp_path) -> None:
    manifest = _sources(tmp_path, ["recA", "recB"])
    root = _open(_cli(manifest, tmp_path / "default"))
    export = root.attrs["training_export"]
    assert export["split"] == {
        "train_ratio": 0.8, "val_ratio": 0.2, "test_ratio": None, "seed": 42, "strategy": "global_random"}
    attrs = dict(root["splits"].attrs)
    assert attrs.pop("created_at_utc")
    assert attrs == {
        "split_mode": "fixed_indices", "train_ratio": 0.8, "val_ratio": 0.2, "test_ratio": None, "seed": 42,
        "strategy": "global_random"}
    train, val, test = export_mod._compute_split_indices(10, train_ratio=0.8, val_ratio=0.2, test_ratio=0.0, seed=42)
    assert _splits(root) == {"train": train.tolist(), "val": val.tolist(), "test": []}
    assert "test_indices" not in root["splits"]
    # The by-frame split puts frames of one recording on both sides.
    assert set(_splits(root)["val"]) & set(_rows_of(root, ["recA"])) or set(_splits(root)["val"]) & set(
        _rows_of(root, ["recB"]))
    # An invocation that does not use the new options records the arguments it recorded before.
    recorded = export["invocation"]["args"]
    assert not {"split_strategy", "val_recording", "test_recording"} & set(recorded)
    assert recorded["split"] == "0.8/0.2" and recorded["seed"] == 42
    config = yaml.safe_load((tmp_path / "default" / "detect_split_v001.yaml").read_text())
    assert config["datasets"]["split_merged"]["split"] == {"train": 0.8, "val": 0.2}
    summary = export_mod.validate_merged_training_zarr(tmp_path / "default" / "zarr" / "set_merged.zarr")
    assert "split_strategy" not in summary


def test_naming_the_default_strategy_gives_the_default_split(tmp_path) -> None:
    manifest = _sources(tmp_path, ["recA", "recB"])
    plain = _open(_cli(manifest, tmp_path / "plain", "--split", "0.6/0.2/0.2", "--seed", "7"))
    named = _open(_cli(
        manifest, tmp_path / "named", "--split", "0.6/0.2/0.2", "--seed", "7", "--split-strategy", "global_random"))
    assert _splits(named) == _splits(plain)
    assert named.attrs["training_export"]["split"] == plain.attrs["training_export"]["split"]
    assert named.attrs["training_export"]["invocation"]["args"]["split_strategy"] == "global_random"


# --- the split by recording ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("names", "val", "test"),
    [
        (["recA", "recB"], ["recB"], []),
        (["recA", "recB", "recC"], ["recC"], []),
        (["recA", "recB", "recC"], ["recB"], ["recC"]),
        (["recA", "recB", "recC", "recD", "recE"], ["recC"], []),
        (["recA", "recB", "recC", "recD", "recE"], ["recB", "recD"], ["recE"]),
    ],
)
def test_every_frame_of_a_recording_is_in_the_split_named_for_it(tmp_path, names, val, test) -> None:
    manifest = _sources(tmp_path, names)
    out = _by_recording(manifest, tmp_path / "out", val=val, test=test)
    root = _open(out)
    train = [name for name in names if name not in val and name not in test]
    splits = _splits(root)

    # The stored indices are exactly the frames of the recordings of each split ...
    assert splits == {"train": _rows_of(root, train), "val": _rows_of(root, val), "test": _rows_of(root, test)}
    # ... they cover every frame once, and no recording has a frame in two splits.
    total = sum(FRAMES[name] for name in names)
    assert sorted(splits["train"] + splits["val"] + splits["test"]) == list(range(total))
    for name in names:
        held = [split for split, rows in splits.items() if set(rows) & set(_rows_of(root, [name]))]
        assert len(held) == 1
    assert ("test_indices" in root["splits"]) == bool(test)

    # The record inside the export: the rule, the recordings of each split and their frames.
    assert root.attrs["training_export"]["split"] == {
        "strategy": "by_recording",
        "recording_rule": "recording_dir_of_zarr_folder_v1",
        "train_recordings": sorted(train),
        "val_recordings": sorted(val),
        "test_recordings": sorted(test),
        "source_recordings": names,
        "source_splits": ["test" if name in test else "val" if name in val else "train" for name in names],
        "recording_frame_counts": {
            "train": {name: FRAMES[name] for name in sorted(train)},
            "val": {name: FRAMES[name] for name in sorted(val)},
            "test": {name: FRAMES[name] for name in sorted(test)},
        },
    }
    attrs = dict(root["splits"].attrs)
    assert attrs.pop("created_at_utc")
    assert attrs == {
        "split_mode": "fixed_indices", "strategy": "by_recording",
        "recording_rule": "recording_dir_of_zarr_folder_v1"}
    # No ratio and no seed made this split, and none is recorded as if it had.
    assert not {"train_ratio", "val_ratio", "test_ratio", "seed"} & set(root.attrs["training_export"]["split"])
    # Everything else the export declares is what a default export declares.
    assert root.attrs["training_export"]["merged_export_contract_version"] == 5
    assert root["source_index"].attrs["mapping_version"] == 3

    summary = export_mod.validate_merged_training_zarr(out, expected_total_samples=total)
    assert summary["split_strategy"] == "by_recording"
    assert summary["split_counts"] == {name: len(rows) for name, rows in splits.items()}
    assert validate_main([str(out)]) == 0


def test_the_side_files_carry_the_same_record_and_the_config_carries_no_ratios(tmp_path) -> None:
    manifest = _sources(tmp_path, ["recA", "recB", "recC"])
    out_dir = tmp_path / "out"
    out = _by_recording(manifest, out_dir, val=["recB"], test=["recC"])
    record = _open(out).attrs["training_export"]["split"]
    assert json.loads(out.with_suffix(".summary.json").read_text())["split"] == record
    merged = json.loads((out_dir / "detect_split_v001.manifest.json").read_text())["merged_export"]
    assert merged["split"] == record
    assert (merged["counts"]["train"], merged["counts"]["val"], merged["counts"]["test"]) == (6, 4, 5)
    config = yaml.safe_load((out_dir / "detect_split_v001.yaml").read_text())
    assert config["datasets"]["split_merged"] == {
        "zarr_path": str(out), "source_type": "refined", "input_format": "gray"}
    assert config["random_seed"] == 42
    recorded = _open(out).attrs["training_export"]["invocation"]["args"]
    assert recorded["split_strategy"] == "by_recording"
    assert recorded["val_recording"] == ["recB"] and recorded["test_recording"] == ["recC"]
    assert recorded["split"] is None


def test_two_stores_of_one_recording_go_to_one_split(tmp_path) -> None:
    # recB and recD are two stores under the folder of recording "pair".
    manifest = _sources(tmp_path, ["recA", "recB", "recC", "recD"], stores={"recB": "pair", "recD": "pair"})
    root = _open(_by_recording(manifest, tmp_path / "out", val=["pair"], test=["recC"]))
    record = root.attrs["training_export"]["split"]
    assert record["source_recordings"] == ["recA", "pair", "recC", "pair"]
    assert record["source_splits"] == ["train", "val", "test", "val"]
    assert record["val_recordings"] == ["pair"]
    assert record["recording_frame_counts"] == {
        "train": {"recA": 6}, "val": {"pair": FRAMES["recB"] + FRAMES["recD"]}, "test": {"recC": 5}}
    assert _splits(root)["val"] == _rows_of(root, ["pair"])
    assert len(_splits(root)["val"]) == 7


def test_the_split_is_the_same_every_time_and_no_seed_changes_it(tmp_path) -> None:
    manifest = _sources(tmp_path, ["recA", "recB", "recC", "recD", "recE"])
    first = _open(_by_recording(manifest, tmp_path / "first", val=["recB", "recD"], test=["recE"]))
    again = _open(_by_recording(manifest, tmp_path / "again", val=["recD", "recB"], test=["recE"]))
    seeded = _open(_by_recording(
        manifest, tmp_path / "seeded", val=["recB", "recD"], test=["recE"], extra=("--seed", "7")))
    for other in (again, seeded):
        assert _splits(other) == _splits(first)
        assert other.attrs["training_export"]["split"] == first.attrs["training_export"]["split"]
    # --seed is still what the training config's random_seed is written from.
    assert yaml.safe_load((tmp_path / "seeded" / "detect_split_v001.yaml").read_text())["random_seed"] == 7
    assert seeded.attrs["training_export"]["invocation"]["args"]["seed"] == 7


# --- reviewed negatives follow their recording ------------------------------------------


def test_reviewed_negative_frames_follow_their_recording(tmp_path) -> None:
    manifest = _sources(tmp_path, ["recA", "recB", "recC"])
    root = _open(_by_recording(manifest, tmp_path / "out", val=["recB"], test=["recC"]))
    states = np.asarray(root["detection_training_supervision/label_state_codes"][:])
    owner = np.asarray(root["source_index/source_dataset_idx"][:])
    source_frames = np.asarray(root["source_index/source_frame_idx"][:])
    splits = _splits(root)
    assert root.attrs["training_export"]["negative_frame_count"] == 4

    # recB (source 1): frames 1 and 3 are reviewed negatives; all four of its frames are in val.
    negatives_b = [row for row in np.nonzero(owner == 1)[0].tolist() if states[row] == 2]
    assert source_frames[negatives_b].tolist() == [1, 3]
    assert set(negatives_b) <= set(splits["val"]) and not set(negatives_b) & set(splits["train"])
    assert sorted(states[splits["val"]].tolist()) == [1, 1, 2, 2]
    # recA (source 0): frames 2 and 5 are reviewed negatives; they stay in train with its positives.
    negatives_a = [row for row in np.nonzero(owner == 0)[0].tolist() if states[row] == 2]
    assert source_frames[negatives_a].tolist() == [2, 5]
    assert set(negatives_a) <= set(splits["train"])
    assert not (set(splits["val"]) | set(splits["test"])) & set(np.nonzero(owner == 0)[0].tolist())
    # A recording's frame count in the record counts its negatives.
    assert root.attrs["training_export"]["split"]["recording_frame_counts"]["val"] == {"recB": 4}


# --- refusals -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("names", "val", "test", "message"),
    [
        (["recA", "recB", "recC"], [], [], "at least one val recording"),
        (["recA", "recB", "recC"], [], ["recC"], "at least one val recording"),
        (["recA", "recB", "recC"], ["recZ"], [], "no source belongs to"),
        (["recA", "recB", "recC"], ["recB"], ["recB"], "both test and val"),
        (["recA", "recB", "recC"], ["recB", "recB"], [], "distinct"),
        (["recA", "recB", "recC"], ["recA", "recB"], ["recC"], "leaves no recording in train"),
        # Fewer recordings than the splits asked for.
        (["recA", "recB"], ["recA"], ["recB"], "leaves no recording in train"),
        (["recA"], ["recA"], [], "leaves no recording in train"),
    ],
)
def test_a_split_by_recording_refuses_what_it_cannot_honour(tmp_path, names, val, test, message) -> None:
    manifest = _sources(tmp_path, names)
    with pytest.raises(ValueError, match=message):
        _by_recording(manifest, tmp_path / "out", val=val, test=test)
    assert not (tmp_path / "out").exists()
    # A dry run refuses the same request.
    with pytest.raises(ValueError, match=message):
        _by_recording(manifest, tmp_path / "out", val=val, test=test, extra=("--dry-run",))


def test_a_refused_request_leaves_an_existing_export_as_it_was(tmp_path) -> None:
    manifest = _sources(tmp_path, ["recA", "recB", "recC"])
    out = _by_recording(manifest, tmp_path / "out", val=["recB"])
    before = _open(out).attrs["training_export"]["created_at_utc"]
    with pytest.raises(ValueError, match="no source belongs to"):
        _by_recording(manifest, tmp_path / "out", val=["recZ"], extra=("--overwrite",))
    assert _open(out).attrs["training_export"]["created_at_utc"] == before
    assert export_mod.validate_merged_training_zarr(out)["split_strategy"] == "by_recording"


def test_a_store_outside_the_recording_layout_is_refused(tmp_path) -> None:
    n_frames, box_frames, negatives = RECORDINGS["recB"]
    loose = tmp_path / "loose_training.zarr"
    _write_source(loose, key_base=90_000, n_frames=n_frames, box_frames=box_frames, negatives=negatives)
    inside = tmp_path / "recordings" / "recA" / "zarr" / "recA_training.zarr"
    _write_source(inside, key_base=10_000, n_frames=6, box_frames=RECORDINGS["recA"][1], negatives=[2, 5])
    manifest = _manifest(tmp_path, [_dataset("recA", inside, 5), _dataset("loose", loose, 3)])
    with pytest.raises(ValueError, match="does not name its recording"):
        _by_recording(manifest, tmp_path / "out", val=["recA"])
    # The default split does not need the layout.
    assert _cli(manifest, tmp_path / "default").is_dir()


def test_a_recording_with_no_frames_cannot_fill_a_split() -> None:
    from types import SimpleNamespace

    specs = [
        SimpleNamespace(source_zarr=Path("/r/recA/zarr/a.zarr"), sample_count=4),
        SimpleNamespace(source_zarr=Path("/r/recB/zarr/b.zarr"), sample_count=0),
    ]
    with pytest.raises(ValueError, match=r"leaves \['val'\] with no frames"):
        export_mod._split_merge_sources_by_recording(specs, val_recordings=["recB"], test_recordings=[])


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        (["--split-strategy", "by_recording", "--val-recording", "recB", "--split", "0.8/0.2"],
         "does not use --split"),
        (["--val-recording", "recB"], "need --split-strategy by_recording"),
        (["--test-recording", "recB"], "need --split-strategy by_recording"),
        (["--split-strategy", "global_random", "--val-recording", "recB"], "need --split-strategy by_recording"),
        (["--split-strategy", "by_time"], "invalid choice"),
    ],
)
def test_the_cli_refuses_options_that_do_not_go_together(tmp_path, capsys, flags, message) -> None:
    manifest = _sources(tmp_path, ["recA", "recB"])
    with pytest.raises(SystemExit):
        _cli(manifest, tmp_path / "out", *flags)
    assert message in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_a_split_by_recording_needs_the_merged_mode(tmp_path, capsys) -> None:
    manifest = _sources(tmp_path, ["recA", "recB"])
    with pytest.raises(SystemExit):
        export_mod.main(["--manifest", str(manifest), "--out-dir", str(tmp_path / "out"), "--split-strategy",
                         "by_recording", "--val-recording", "recB"])
    assert "needs --merge" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_the_function_refuses_an_unknown_strategy_and_recordings_without_one(tmp_path) -> None:
    manifest_path = _sources(tmp_path, ["recA", "recB"])
    manifest = TrainingManifest.model_validate(json.loads(manifest_path.read_text()))
    common = dict(
        manifest=manifest, manifest_path=manifest_path, out_zarr=tmp_path / "o.zarr", merged_dataset_id=None,
        overwrite=True, train_ratio=0.8, val_ratio=0.2, test_ratio=0.0, seed=42, include_rgb=False,
        copy_batch_size=2, invocation={},
    )
    with pytest.raises(ValueError, match="Unsupported split_strategy"):
        export_mod._export_merged(**common, split_strategy="by_time")
    with pytest.raises(ValueError, match="need split_strategy='by_recording'"):
        export_mod._export_merged(**common, val_recordings=["recB"])
    assert not (tmp_path / "o.zarr").exists()


def test_a_dry_run_reports_the_split_and_writes_nothing(tmp_path, capsys) -> None:
    manifest = _sources(tmp_path, ["recA", "recB", "recC"])
    code = export_mod.main([
        "--manifest", str(manifest), "--merge", "--out-dir", str(tmp_path / "out"), "--dry-run",
        "--split-strategy", "by_recording", "--val-recording", "recB"])
    assert code == 0
    printed = capsys.readouterr().out
    assert 'Split by recording: {"train": {"recA": 6, "recC": 5}, "val": {"recB": 4}, "test": {}}' in printed
    assert not (tmp_path / "out").exists()


# --- the validator ------------------------------------------------------------------------


@pytest.fixture
def paired(tmp_path) -> Path:
    """recA train; recB and recD are two stores of recording "pair" in val; recC test."""

    manifest = _sources(tmp_path, ["recA", "recB", "recC", "recD"], stores={"recB": "pair", "recD": "pair"})
    out = _by_recording(manifest, tmp_path / "out", val=["pair"], test=["recC"])
    export_mod.validate_merged_training_zarr(out)
    return out


def _edit_split_record(path: Path, **changes) -> None:
    root = _open(path, "r+")
    export = dict(root.attrs["training_export"])
    export["split"] = {**export["split"], **changes}
    root.attrs["training_export"] = export


def test_the_validator_catches_a_frame_moved_to_another_split(paired) -> None:
    root = _open(paired, "r+")
    train = np.asarray(root["splits/train_indices"][:])
    val = np.asarray(root["splits/val_indices"][:])
    # Swap one frame of recA with one frame of the val recording: coverage stays exact.
    train[0], val[0] = val[0], train[0]
    root["splits/train_indices"][:] = train
    root["splits/val_indices"][:] = val
    with pytest.raises(ValueError, match="train indices are not the rows of the train recordings"):
        export_mod.validate_merged_training_zarr(paired)


def test_the_validator_catches_a_recording_in_two_splits(paired) -> None:
    # The second store of "pair" is recorded in train while the first stays in val.
    _edit_split_record(paired, source_splits=["train", "val", "test", "train"])
    with pytest.raises(ValueError, match=r"recordings in more than one split: \['pair'\]"):
        export_mod.validate_merged_training_zarr(paired)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"source_recordings": ["recA", "pair", "recC", "other"]}, "is recorded as recording 'other'"),
        ({"val_recordings": ["pair", "recA"]}, "val_recordings .* is not what the sources give"),
        ({"train_recordings": []}, "train_recordings .* is not what the sources give"),
        ({"recording_frame_counts": {"train": {"recA": 6}, "val": {"pair": 6}, "test": {"recC": 5}}},
         "recording_frame_counts .* is not what the source index gives"),
        ({"recording_rule": "something_else"}, "recording_rule must be"),
        ({"source_splits": ["train", "val", "test"]}, "one entry per source"),
        ({"source_splits": ["train", "val", "held", "val"]}, "must be train, val or test"),
        ({"strategy": "global_random"}, "split strategy disagrees"),
    ],
)
def test_the_validator_catches_a_record_that_does_not_match_the_export(paired, changes, message) -> None:
    _edit_split_record(paired, **changes)
    with pytest.raises(ValueError, match=message):
        export_mod.validate_merged_training_zarr(paired)


def test_the_validator_catches_a_source_path_of_another_recording(paired) -> None:
    root = _open(paired, "r+")
    paths = [str(value) for value in root["source_index/source_zarr_path"][:]]
    paths[0] = paths[0].replace("/recA/zarr/", "/elsewhere/zarr/")
    root["source_index/source_zarr_path"][:] = np.asarray(paths, dtype=object)
    with pytest.raises(ValueError, match="its path .* belongs to 'elsewhere'"):
        export_mod.validate_merged_training_zarr(paired)


def test_the_validator_catches_a_stored_strategy_that_disagrees_with_the_record(paired) -> None:
    _open(paired, "r+")["splits"].attrs["strategy"] = "global_random"
    with pytest.raises(ValueError, match="split strategy disagrees"):
        export_mod.validate_merged_training_zarr(paired)


def test_the_validator_requires_a_val_recording(tmp_path) -> None:
    manifest = _sources(tmp_path, ["recA", "recB"])
    out = _by_recording(manifest, tmp_path / "out", val=["recB"])
    root = _open(out, "r+")
    # Every frame moved to train and the record rewritten to match: nothing is left to validate on.
    everything = np.arange(10, dtype=np.int64)
    root["splits"].create_array("train_indices", data=everything, overwrite=True)
    root["splits"].create_array("val_indices", data=np.empty(0, dtype=np.int64), overwrite=True)
    _edit_split_record(
        out, source_splits=["train", "train"], train_recordings=["recA", "recB"], val_recordings=[],
        recording_frame_counts={"train": {"recA": 6, "recB": 4}, "val": {}, "test": {}})
    with pytest.raises(ValueError, match="no recording is in val"):
        export_mod.validate_merged_training_zarr(out)


# --- the trainer reads the stored split as it is -----------------------------------------


@pytest.mark.parametrize("sampling_strategy", ["balanced", "proportional"])
def test_the_training_dataset_uses_the_stored_split_by_recording(tmp_path, sampling_strategy) -> None:
    manifest = _sources(tmp_path, ["recA", "recB", "recC"])
    out_dir = tmp_path / "out"
    out = _by_recording(manifest, out_dir, val=["recB"], test=["recC"])
    root = _open(out)
    splits = _splits(root)
    # The dataset entry the export wrote for the trainer; it names no split ratios.
    datasets = yaml.safe_load((out_dir / "detect_split_v001.yaml").read_text())["datasets"]
    config = ZarrDatasetConfig(datasets=datasets, task="detect", sampling_strategy=sampling_strategy)
    train = create_zarr_dataset(config, mode="train")
    val = create_zarr_dataset(config, mode="val")
    assert {path for path, _row in train.indices + val.indices} == {str(out)}
    assert sorted(row for _path, row in train.indices) == splits["train"] == _rows_of(root, ["recA"])
    assert sorted(row for _path, row in val.indices) == splits["val"] == _rows_of(root, ["recB"])
    # The held-out test recording is read by neither.
    assert not {row for _path, row in train.indices + val.indices} & set(_rows_of(root, ["recC"]))
    # Negatives reach the dataset in the split of their recording: recB's frames 1 and 3 have no box.
    empty = [row for _path, row in val.indices if val._get_bbox_data(str(out), int(row))["bboxes"].shape[0] == 0]
    assert len(empty) == 2


# --- the source record (#663) is unaffected -----------------------------------------------


def test_the_source_record_is_the_same_for_either_split(tmp_path) -> None:
    manifest = _sources(tmp_path, ["recA", "recB", "recC"])
    default = _cli(manifest, tmp_path / "default")
    by_recording = _by_recording(manifest, tmp_path / "by_recording", val=["recB"], test=["recC"])
    records = [_open(path).attrs["training_export"][sd.SOURCE_RUN_DIGESTS_KEY] for path in (default, by_recording)]
    assert sd.validate_source_run_digests(records[1]) == records[1]
    assert records[0] == records[1]
    for path in (default, by_recording):
        report = check.check_training_export_source_digests(path)
        assert [source["status"] for source in report["sources"]] == ["unchanged"] * 3
    # Apart from the splits, the two exports hold the same arrays.
    first, second = _open(default), _open(by_recording)
    for array in ("raw_video/images_ds", "source_index/source_dataset_idx", "source_index/source_frame_idx",
                  "detection_training_supervision/label_state_codes"):
        assert np.array_equal(np.asarray(first[array][:]), np.asarray(second[array][:]))


# --- one rule, shared with the mask exporter ---------------------------------------------


def test_the_mask_exporter_uses_the_same_rule_objects() -> None:
    assert mask_export_mod.recording_of_store is helpers.recording_of_store
    assert mask_export_mod.RECORDING_RULE is helpers.RECORDING_RULE == "recording_dir_of_zarr_folder_v1"
    assert mask_export_mod.SPLIT_STRATEGY_CHOICES is helpers.SPLIT_STRATEGY_CHOICES == (
        "global_random", "by_recording")
    assert export_mod.split_by_recording is helpers.split_by_recording is mask_export_mod.split_by_recording


def test_the_shared_rule_requires_test_unless_told_val() -> None:
    sources = [(Path("/r/recA/zarr/a.zarr"), 3), (Path("/r/recB/zarr/b.zarr"), 2), (Path("/r/recA/zarr/c.zarr"), 1)]
    with pytest.raises(ValueError, match=r"needs at least one test recording \(--test-recording\)\."):
        helpers.split_by_recording(sources, test_recordings=[], val_recordings=["recB"])
    with pytest.raises(ValueError, match=r"needs at least one val recording \(--val-recording\)\."):
        helpers.split_by_recording(sources, test_recordings=["recB"], val_recordings=[], required="val")
    with pytest.raises(ValueError, match="required must be"):
        helpers.split_by_recording(sources, test_recordings=["recB"], val_recordings=[], required="train")
    train, val, test, record, names = helpers.split_by_recording(
        sources, test_recordings=[], val_recordings=["recB"], required="val")
    assert (train.tolist(), val.tolist(), test.tolist()) == ([0, 1, 2, 5], [3, 4], [])
    assert names == ["train", "val", "train"]
    assert record == {
        "strategy": "by_recording", "recording_rule": "recording_dir_of_zarr_folder_v1",
        "train_recordings": ["recA"], "val_recordings": ["recB"], "test_recordings": [],
        "source_recordings": ["recA", "recB", "recA"], "source_splits": ["train", "val", "train"],
    }
    assert helpers.split_recording_row_counts(record["source_recordings"], names, [3, 2, 1]) == {
        "train": {"recA": 4}, "val": {"recB": 2}, "test": {}}
    # The check accepts the record against the rows it describes, with or without row counts.
    owner = np.asarray([0, 0, 0, 1, 1, 2])
    indices = {"train": train, "val": val, "test": test}
    paths = [str(path) for path, _count in sources]
    assert helpers.check_split_by_recording(
        record, source_paths=paths, row_source_index=owner, split_indices=indices) == []
    assert helpers.check_split_by_recording(
        {"strategy": "global_random"}, source_paths=paths, row_source_index=owner, split_indices=indices
    ) == ["split record is not a split by recording."]
