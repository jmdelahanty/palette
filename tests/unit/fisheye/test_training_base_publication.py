from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pytest
import zarr

from fisheye.training import training_base_publication as publication_mod
from fisheye.shared.zarr.training_image_storage import (
    SAMPLED_TRAINING_IMAGE_STORAGE_SCHEMA_ID,
    sampled_training_downsample_transform,
)
from fisheye.utils.import_sampled_training_pynvvc import (
    SampledTrainingImportResult,
)


def _fake_import(*, zarr_path: Path, **kwargs) -> SampledTrainingImportResult:
    root = zarr.open_group(str(zarr_path), mode="w", zarr_format=3)
    root.attrs.update({"zarr_purpose": "training", "zarr_use": "training"})
    raw = root.create_group("raw_video")
    raw.create_array(
        "images_full",
        data=np.arange(3 * 4 * 5, dtype=np.uint8).reshape(3, 4, 5),
        chunks=(1, 4, 5),
        compressors=[],
    )
    raw["images_full"].attrs.update(
        {
            "storage_contract_schema_id": SAMPLED_TRAINING_IMAGE_STORAGE_SCHEMA_ID,
            "access_unit": "complete_sampled_frame",
        }
    )
    raw.create_array(
        "images_ds",
        data=np.arange(3 * 2 * 3, dtype=np.uint8).reshape(3, 2, 3),
        chunks=(1, 2, 3),
        compressors=[],
    )
    transform = sampled_training_downsample_transform(
        source_hw=(4, 5),
        target_hw=(2, 3),
        method="nearest",
        preserve_aspect=False,
    )
    raw["images_ds"].attrs.update(
        {
            "storage_contract_schema_id": SAMPLED_TRAINING_IMAGE_STORAGE_SCHEMA_ID,
            "access_unit": "complete_sampled_frame",
            "source_to_stored_transform": transform,
        }
    )
    raw.attrs.update(
        {
            "downsample_method": "nearest",
            "downsample_preserve_aspect": False,
            "downsample_transform": transform,
        }
    )
    raw.create_array(
        "original_frame_indices",
        data=np.asarray([0, 3, 6], dtype=np.int32),
        chunks=(3,),
    )
    return SampledTrainingImportResult(
        zarr_path=zarr_path,
        source_video_path=Path(kwargs["video_path"]),
        imported_frame_count=3,
        source_frame_count=10,
        frame_step=3,
        skip_tail_frames=1,
        original_resolution=(4, 5),
        downsampled_resolution=(2, 3),
        decode_backend="test",
        duration_s=0.1,
    )


def _inputs(tmp_path: Path) -> dict[str, object]:
    scratch = tmp_path / "node" / "job"
    scratch.mkdir(parents=True)
    video = tmp_path / "video.mp4"
    video.write_bytes(b"video")
    recording = tmp_path / "recording"
    recording.mkdir()
    h5 = recording / "raw.h5"
    h5.write_bytes(b"h5")
    config = tmp_path / "config.yaml"
    config.write_text("import: {}\n", encoding="utf-8")
    return {
        "destination": tmp_path / "published" / "training.zarr",
        "scratch_root": scratch,
        "video_path": video,
        "source_frame_count": 10,
        "frame_step": 3,
        "skip_tail_frames": 1,
        "config_path": config,
        "camera_id": "2010094",
        "recording_dir": recording,
        "h5_path": h5,
        "require_cuda": False,
    }


def test_publish_sampled_training_base_is_atomic_and_ineligible(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(publication_mod, "import_sampled_training_pynvvc", _fake_import)
    inputs = _inputs(tmp_path)
    result = publication_mod.publish_sampled_training_base(**inputs)

    destination = Path(inputs["destination"])
    root = zarr.open_group(str(destination), mode="r", use_consolidated=False)
    assert result["status"] == "complete"
    assert result["validation"]["full_chunks"] == [1, 4, 5]
    assert result["validation"]["downsampled_chunks"] == [1, 2, 3]
    assert result["physical_inventory"]["content_sha256"]
    assert root.attrs["training_artifact_status"] == "awaiting_detection_review"
    assert root.attrs["stage_selector_eligible"] is False
    assert root.attrs["registry_activation"] == "deferred"
    assert (
        root.attrs["sampled_training_base_publication"]["metadata_mode"]
        == "direct_mutable"
    )
    provenance = root.attrs["sampled_training_base_publication"]["run_provenance"]
    assert provenance["params"]["full_chunks"] == [1, 4, 5]
    assert provenance["params"]["downsampled_chunks"] == [1, 2, 3]
    assert provenance["params"]["downsample_transform"]["stored_shape_hw"] == [
        2,
        3,
    ]
    config_artifact = next(
        item
        for item in provenance["input_artifacts"]
        if item["role"] == "import_config"
    )
    assert len(config_artifact["sha256"]) == 64
    assert not list(destination.parent.glob(".*.publish_tmp.*"))


def test_training_publication_refuses_failed_optional_diagnostic_before_decoder(
    tmp_path: Path, monkeypatch,
) -> None:
    inputs = _inputs(tmp_path)
    (Path(inputs["recording_dir"]) / "recording_manifest.json").write_text(json.dumps({
        "preflight": {"status": "pass", "h5": {"optional_status": "fail"}},
    }))

    def unexpected_import(**kwargs):
        raise AssertionError("failed training input reached decoder")

    monkeypatch.setattr(publication_mod, "import_sampled_training_pynvvc", unexpected_import)
    with pytest.raises(ValueError, match="h5_optional=fail"):
        publication_mod.publish_sampled_training_base(**inputs)
    assert not Path(inputs["destination"]).exists()


def test_validate_sampled_training_base_rejects_multi_frame_chunks(
    tmp_path: Path,
) -> None:
    archive = tmp_path / "bad.zarr"
    root = zarr.open_group(str(archive), mode="w", zarr_format=3)
    root.attrs["zarr_purpose"] = "training"
    raw = root.create_group("raw_video")
    raw.create_array(
        "images_full",
        data=np.zeros((3, 4, 5), dtype=np.uint8),
        chunks=(3, 4, 5),
    )
    raw.create_array(
        "images_ds",
        data=np.zeros((3, 2, 3), dtype=np.uint8),
        chunks=(1, 2, 3),
    )
    raw.create_array(
        "original_frame_indices",
        data=np.asarray([0, 3, 6], dtype=np.int32),
    )
    with pytest.raises(ValueError, match="complete one-frame physical chunks"):
        publication_mod.validate_sampled_training_base(
            archive,
            source_frame_count=10,
            frame_step=3,
            skip_tail_frames=1,
        )


def test_validate_sampled_training_base_rejects_spatially_split_frames(
    tmp_path: Path,
) -> None:
    archive = tmp_path / "bad-spatial.zarr"
    root = zarr.open_group(str(archive), mode="w", zarr_format=3)
    root.attrs["zarr_purpose"] = "training"
    raw = root.create_group("raw_video")
    full = raw.create_array(
        "images_full",
        data=np.zeros((3, 4, 5), dtype=np.uint8),
        chunks=(1, 2, 5),
    )
    downsampled = raw.create_array(
        "images_ds",
        data=np.zeros((3, 2, 3), dtype=np.uint8),
        chunks=(1, 2, 3),
    )
    transform = sampled_training_downsample_transform(
        source_hw=(4, 5),
        target_hw=(2, 3),
        method="nearest",
        preserve_aspect=False,
    )
    full.attrs["storage_contract_schema_id"] = SAMPLED_TRAINING_IMAGE_STORAGE_SCHEMA_ID
    downsampled.attrs.update(
        {
            "storage_contract_schema_id": SAMPLED_TRAINING_IMAGE_STORAGE_SCHEMA_ID,
            "source_to_stored_transform": transform,
        }
    )
    raw.attrs.update(
        {
            "downsample_method": "nearest",
            "downsample_preserve_aspect": False,
            "downsample_transform": transform,
        }
    )
    raw.create_array(
        "original_frame_indices",
        data=np.asarray([0, 3, 6], dtype=np.int32),
    )

    with pytest.raises(ValueError, match="complete one-frame physical chunks"):
        publication_mod.validate_sampled_training_base(
            archive,
            source_frame_count=10,
            frame_step=3,
            skip_tail_frames=1,
        )


def test_publish_sampled_training_base_refuses_existing_destination(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(publication_mod, "import_sampled_training_pynvvc", _fake_import)
    inputs = _inputs(tmp_path)
    destination = Path(inputs["destination"])
    destination.mkdir(parents=True)
    with pytest.raises(FileExistsError, match="destination exists"):
        publication_mod.publish_sampled_training_base(**inputs)


# --- frames chosen by an explicit list ----------------------------------------


def _fake_listed_import(*, zarr_path: Path, **kwargs) -> SampledTrainingImportResult:
    """The fake importer, honouring an explicit frame list."""

    result = _fake_import(zarr_path=zarr_path, **kwargs)
    frame_list = kwargs.get("frame_list")
    if frame_list is None:
        return result
    assert kwargs["frame_step"] is None
    root = zarr.open_group(str(zarr_path), mode="a", zarr_format=3)
    raw = root["raw_video"]
    del raw["original_frame_indices"]
    raw.create_array(
        "original_frame_indices",
        data=np.asarray(frame_list, dtype=np.int32),
        chunks=(len(frame_list),),
    )
    raw.attrs["frame_selection"] = "explicit_frame_list"
    return SampledTrainingImportResult(
        zarr_path=zarr_path,
        source_video_path=Path(kwargs["video_path"]),
        imported_frame_count=len(frame_list),
        source_frame_count=10,
        frame_step=None,
        skip_tail_frames=1,
        original_resolution=(4, 5),
        downsampled_resolution=(2, 3),
        decode_backend="test",
        duration_s=0.1,
        frame_selection="explicit_frame_list",
    )


def _listed_inputs(tmp_path: Path, indices: object) -> dict[str, object]:
    inputs = _inputs(tmp_path)
    frame_list = tmp_path / "frames.json"
    frame_list.write_text(
        json.dumps(
            {
                "schema_id": "palette.sampled_training_frame_list",
                "schema_version": 1,
                "source_frame_indices": indices,
            }
        ),
        encoding="utf-8",
    )
    inputs["frame_step"] = None
    inputs["frame_list_path"] = frame_list
    return inputs


def test_publish_from_a_frame_list_records_the_list_file_and_no_step(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(
        publication_mod, "import_sampled_training_pynvvc", _fake_listed_import
    )
    inputs = _listed_inputs(tmp_path, [1, 4, 8])

    result = publication_mod.publish_sampled_training_base(**inputs)

    destination = Path(inputs["destination"])
    root = zarr.open_group(str(destination), mode="r", use_consolidated=False)
    assert result["status"] == "complete"
    assert result["import"]["frame_step"] is None
    assert result["import"]["frame_selection"] == "explicit_frame_list"
    assert result["validation"]["frame_selection"] == "explicit_frame_list"
    assert root["raw_video/original_frame_indices"][:].tolist() == [1, 4, 8]
    provenance = root.attrs["sampled_training_base_publication"]["run_provenance"]
    assert provenance["params"]["frame_selection"] == "explicit_frame_list"
    assert provenance["params"]["selected_frame_count"] == 3
    assert "frame_step" not in provenance["params"]
    list_artifact = next(
        item for item in provenance["input_artifacts"] if item["role"] == "frame_list"
    )
    import hashlib

    frame_list_file = Path(inputs["frame_list_path"])
    assert list_artifact["path"] == str(frame_list_file.resolve())
    assert list_artifact["sha256"] == hashlib.sha256(
        frame_list_file.read_bytes()
    ).hexdigest()
    assert not list(destination.parent.glob(".*.publish_tmp.*"))
    # A version 1 list does not say how its frames were chosen.
    assert "frame_list_selection" not in provenance["params"]


def test_publish_keeps_how_a_version_2_frame_list_chose_its_frames(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(
        publication_mod, "import_sampled_training_pynvvc", _fake_listed_import
    )
    inputs = _listed_inputs(tmp_path, [1, 4, 8])
    selection = {
        "method_id": "palette.motion_weighted_crop_detection_frames",
        "method_version": 1,
        "parameters": {"moving_threshold_px": 12.0},
        "frame_motion_class": ["moving", "still", "moving"],
    }
    Path(inputs["frame_list_path"]).write_text(
        json.dumps(
            {
                "schema_id": "palette.sampled_training_frame_list",
                "schema_version": 2,
                "source_frame_indices": [1, 4, 8],
                "selection": selection,
            }
        ),
        encoding="utf-8",
    )

    publication_mod.publish_sampled_training_base(**inputs)

    root = zarr.open_group(
        str(Path(inputs["destination"])), mode="r", use_consolidated=False
    )
    assert root["raw_video/original_frame_indices"][:].tolist() == [1, 4, 8]
    params = root.attrs["sampled_training_base_publication"]["run_provenance"][
        "params"
    ]
    assert params["frame_selection"] == "explicit_frame_list"
    assert params["frame_list_selection"] == selection


def test_a_fixed_step_publication_record_keeps_its_earlier_parameters(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(publication_mod, "import_sampled_training_pynvvc", _fake_import)
    inputs = _inputs(tmp_path)

    publication_mod.publish_sampled_training_base(**inputs)

    root = zarr.open_group(
        str(inputs["destination"]), mode="r", use_consolidated=False
    )
    provenance = root.attrs["sampled_training_base_publication"]["run_provenance"]
    assert sorted(provenance["params"]) == [
        "config_path",
        "downsample_transform",
        "downsampled_chunks",
        "frame_step",
        "full_chunks",
        "gpu_id",
        "image_storage_contract_schema_id",
        "skip_tail_frames",
        "source_frame_count",
    ]
    assert provenance["params"]["frame_step"] == 3
    assert [item["role"] for item in provenance["input_artifacts"]] == [
        "source_video",
        "source_h5",
        "import_config",
    ]


@pytest.mark.parametrize(
    "indices,reason",
    [
        ([1, 4, 9], "last frame that may be selected is 8"),
        ([4, 1], "strictly increasing"),
        ([], "empty"),
    ],
)
def test_publish_refuses_a_bad_frame_list_before_the_decoder(
    tmp_path: Path, monkeypatch, indices: list[int], reason: str
) -> None:
    def unexpected_import(**kwargs):
        raise AssertionError("a refused frame list reached the decoder")

    monkeypatch.setattr(
        publication_mod, "import_sampled_training_pynvvc", unexpected_import
    )
    inputs = _listed_inputs(tmp_path, indices)

    with pytest.raises(ValueError, match=reason):
        publication_mod.publish_sampled_training_base(**inputs)
    assert not Path(inputs["destination"]).exists()


def test_publish_needs_exactly_one_way_to_choose_frames(
    tmp_path: Path, monkeypatch
) -> None:
    def unexpected_import(**kwargs):
        raise AssertionError("an ambiguous frame plan reached the decoder")

    monkeypatch.setattr(
        publication_mod, "import_sampled_training_pynvvc", unexpected_import
    )
    both = _listed_inputs(tmp_path, [1, 4, 8])
    both["frame_step"] = 3
    with pytest.raises(ValueError, match="exactly one of frame_step or frame_list_path"):
        publication_mod.publish_sampled_training_base(**both)
    neither = dict(both, frame_step=None, frame_list_path=None)
    with pytest.raises(ValueError, match="exactly one of frame_step or frame_list_path"):
        publication_mod.publish_sampled_training_base(**neither)


def test_publish_refuses_when_the_decoded_frames_are_not_the_listed_ones(
    tmp_path: Path, monkeypatch
) -> None:
    # The fake importer here ignores the list and writes frames 0, 3, 6.
    def wrong_frames_import(*, zarr_path: Path, **kwargs):
        result = _fake_import(zarr_path=zarr_path, **kwargs)
        root = zarr.open_group(str(zarr_path), mode="a", zarr_format=3)
        root["raw_video"].attrs["frame_selection"] = "explicit_frame_list"
        return result

    monkeypatch.setattr(
        publication_mod, "import_sampled_training_pynvvc", wrong_frames_import
    )
    inputs = _listed_inputs(tmp_path, [1, 4, 8])

    with pytest.raises(ValueError, match="does not equal the declared sampling plan"):
        publication_mod.publish_sampled_training_base(**inputs)
    assert not Path(inputs["destination"]).exists()


def test_publisher_cli_takes_a_step_or_a_list_but_not_both(tmp_path: Path) -> None:
    from fisheye.utils import publish_sampled_training_base as cli

    common = [
        "--destination", str(tmp_path / "out.zarr"),
        "--scratch-root", str(tmp_path),
        "--video-path", str(tmp_path / "video.mp4"),
        "--source-frame-count", "10",
        "--recording-dir", str(tmp_path),
    ]
    listed = cli._parse_args([*common, "--frame-list", str(tmp_path / "frames.json")])  # noqa: SLF001
    assert listed.frame_step is None
    assert listed.frame_list == tmp_path / "frames.json"
    stepped = cli._parse_args([*common, "--frame-step", "5"])  # noqa: SLF001
    assert stepped.frame_step == 5
    assert stepped.frame_list is None
    with pytest.raises(SystemExit):
        cli._parse_args([*common, "--frame-step", "5", "--frame-list", "x.json"])  # noqa: SLF001
    with pytest.raises(SystemExit):
        cli._parse_args(common)  # noqa: SLF001
