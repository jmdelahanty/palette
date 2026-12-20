from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import zarr

from fisheye.shared.crop_geometry import resolve_full_frame_shape
from fisheye.shared.roi_pixel_contract import ORANGE_MONO_PYNVVC_LUMA_CONTRACT_NAME
from fisheye.shared.zarr.training_image_storage import (
    SAMPLED_TRAINING_IMAGE_STORAGE_SCHEMA_ID,
    sampled_training_downsample_transform,
)
from fisheye.utils import import_sampled_training_pynvvc as import_mod
from fisheye.utils.import_sampled_training_pynvvc import import_sampled_training_pynvvc


class _FakePynvvcReader:
    def __init__(
        self, video_path: Path, *, start_frame: int = 0, gpu_id: int = 0
    ) -> None:
        assert start_frame == 0
        self.source_height = 4
        self.source_width = 5
        self.closed = False

    def iter_frames(self):
        for idx in range(10):
            yield torch.full((4, 5), idx, dtype=torch.uint8)

    def close(self) -> None:
        self.closed = True


def test_downsample_defaults_to_square_640_detection_training_input() -> None:
    assert import_mod._downsample_config({}) == (  # noqa: SLF001
        True,
        (640, 640),
        "area",
        False,
    )


def test_direct_cli_is_retired(capsys) -> None:
    assert import_mod.main([]) == 2
    assert "publish_sampled_training_base" in capsys.readouterr().err


@pytest.mark.parametrize("manifest_text,reason", [
    ('{"preflight": {"h5": {"optional_status": "fail"}}}', "h5_optional=fail"),
    ('{"session_uuid": "first", "session_uuid": "second"}', "duplicate"),
    ('{broken', "strict JSON"),
])
def test_sampled_constructor_refuses_invalid_manifest_before_media(
    tmp_path: Path, monkeypatch, manifest_text: str, reason: str,
) -> None:
    video = tmp_path / "video.mp4"
    video.write_bytes(b"video")
    (tmp_path / "recording_manifest.json").write_text(manifest_text)

    def unexpected_probe(*args, **kwargs):
        raise AssertionError("invalid manifest reached media probe")

    monkeypatch.setattr(import_mod, "probe_video_colorimetry_attrs", unexpected_probe)
    with pytest.raises(ValueError, match=reason):
        import_sampled_training_pynvvc(
            video_path=video, zarr_path=tmp_path / "training.zarr",
            source_frame_count=10, frame_step=3, recording_dir=tmp_path,
            require_cuda=False, reader_factory=_FakePynvvcReader,
        )
    assert not (tmp_path / "training.zarr").exists()


def test_import_sampled_training_pynvvc_writes_luma_training_zarr(
    tmp_path: Path,
    monkeypatch,
) -> None:
    video = tmp_path / "Cam2010093_demo.mp4"
    video.write_bytes(b"placeholder")
    with video.with_name(f"{video.stem}_meta.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["recording_frame_id", "timestamp", "timestamp_sys"],
        )
        writer.writeheader()
        for index in range(10):
            writer.writerow(
                {
                    "recording_frame_id": index,
                    "timestamp": 1_000_000_000 + index * 10_000_000,
                    "timestamp_sys": 2_000_000_000 + index * 10_000_000,
                }
            )
    h5_path = tmp_path / "raw" / "demo.h5"
    h5_path.parent.mkdir(parents=True)
    h5_path.write_bytes(b"h5-placeholder")
    (tmp_path / "recording_manifest.json").write_text(
        json.dumps(
            {
                "recording_id": "2026-06-23T16-01-09Z_arena_1",
                "session_uuid": "2026-06-23T16-01-09Z_arena_1",
                "recording_name": "2026-06-23T16-01-09Z_arena_1_RedScare",
                "recording_type": "behavior",
                "recording_subtype": "free",
                "behavior_mode": "free",
                "artifact_schema_id": "behavior_v1",
                "protocol_name": "RedScare",
                "arena_id": "1",
                "camera_id": "2010093",
                "dish_design": "palm1",
            }
        ),
        encoding="utf-8",
    )
    config = tmp_path / "import.yaml"
    config.write_text(
        """
import:
  resolutions: both
  batch_size: 2
  downsampled:
    size: [2, 3]
    method: nearest
    preserve_aspect: false
""",
        encoding="utf-8",
    )
    out = tmp_path / "demo_training.zarr"
    monkeypatch.setattr(
        import_mod,
        "probe_video_colorimetry_attrs",
        lambda path: {
            "video_color_range": "pc",
            "video_color_space": "bt709",
            "video_color_transfer": "bt709",
            "video_color_primaries": "bt709",
            "source_video_colorimetry_source": "ffprobe_stream",
        },
    )

    result = import_sampled_training_pynvvc(
        video_path=video,
        zarr_path=out,
        source_frame_count=10,
        frame_step=3,
        skip_tail_frames=1,
        config_path=config,
        camera_id="2010093",
        recording_dir=tmp_path,
        h5_path=h5_path,
        require_cuda=False,
        reader_factory=_FakePynvvcReader,
    )

    assert result.imported_frame_count == 3
    assert result.decode_backend == "pynvvc_luma"
    root = zarr.open_group(str(out), mode="r")
    raw = root["raw_video"]
    assert root.attrs["zarr_purpose"] == "training"
    assert root.attrs["zarr_use"] == "training"
    assert root.attrs["recording_id"] == "2026-06-23T16-01-09Z_arena_1"
    assert root.attrs["recording_name"] == "2026-06-23T16-01-09Z_arena_1_RedScare"
    assert root.attrs["protocol_name"] == "RedScare"
    assert root.attrs["source_video_width"] == 5
    assert root.attrs["source_video_height"] == 4
    assert root.attrs["video_width"] == 5
    assert root.attrs["video_height"] == 4
    assert raw.attrs["decode_backend"] == "pynvvc_luma"
    assert raw.attrs["decode_contract_status"] == "canonical_orange_mono_pynvvc_luma"
    assert raw.attrs["source_pixels"] == "raw_camera_video"
    assert raw.attrs["source_pixel_contract"] == "orange.camera.mono8.full_frame.v1"
    assert raw.attrs["source_pixel_range"] == "0_255"
    assert raw.attrs["applied_range_semantics"] == "orange_mono8_full_range_0_255"
    assert raw.attrs["container_color_range_observed"] == "pc"
    assert raw.attrs["video_color_range"] == "pc"
    assert raw.attrs["video_color_space"] == "bt709"
    assert raw.attrs["video_color_transfer"] == "bt709"
    assert raw.attrs["video_color_primaries"] == "bt709"
    assert raw.attrs["source_video_colorimetry_source"] == "ffprobe_stream"
    assert root.attrs["video_color_range"] == "pc"
    assert root.attrs["video_color_space"] == "bt709"
    assert raw.attrs["pixel_contract_name"] == ORANGE_MONO_PYNVVC_LUMA_CONTRACT_NAME
    assert raw.attrs["color_range"] == "source_full_range_0_255_container_observed_pc"
    assert raw.attrs["stored_luma_color_range"] == "source_full_range_0_255_y_plane"
    assert raw.attrs["frame_step"] == 3
    assert raw.attrs["source_frame_count"] == 10
    assert raw.attrs["source_video_width"] == 5
    assert raw.attrs["source_video_height"] == 4
    assert raw.attrs["video_width"] == 5
    assert raw.attrs["video_height"] == 4
    assert raw.attrs["import_profile"] == "sampled_training_pynvvc_luma"
    assert raw.attrs["import_profile_schema_id"] == "palette.import_profile_contract.v1"
    assert raw.attrs["source_video_fingerprint_strategy"] == "stat_v1"
    assert raw.attrs["source_video_fingerprint"]
    assert raw.attrs["source_video_fingerprint_payload"]["frame_count"] == 10
    assert raw.attrs["source_video_size_bytes"] == len(b"placeholder")
    assert raw.attrs["source_h5"] == "demo.h5"
    assert raw.attrs["source_h5_path"] == str(h5_path)
    assert raw.attrs["source_h5_fingerprint_strategy"] == "stat_v1"
    assert raw.attrs["source_h5_fingerprint"]
    assert (
        root.attrs["source_video_fingerprint"] == raw.attrs["source_video_fingerprint"]
    )
    assert root.attrs["source_h5_fingerprint"] == raw.attrs["source_h5_fingerprint"]
    assert raw.attrs["original_resolution"] == [4, 5]
    assert resolve_full_frame_shape(root) == (4, 5)
    assert raw["original_frame_indices"][:].tolist() == [0, 3, 6]
    assert "timestamps" not in raw
    assert raw.attrs["source_acquisition_frame_clock_available"] is True
    assert (
        raw.attrs["source_acquisition_frame_clock_join"]
        == "raw_video/original_frame_indices -> parent_frame_index"
    )
    clock = root[root.attrs["acquisition_frame_clock_ref"]]
    assert clock["parent_frame_index"][:].tolist() == list(range(10))
    assert clock["camera_timestamp_ns"][:].tolist()[3] == 1_030_000_000
    assert raw["images_full"].shape == (3, 4, 5)
    assert raw["images_ds"].shape == (3, 2, 3)
    assert raw["images_full"].chunks == (1, 4, 5)
    assert raw["images_ds"].chunks == (1, 2, 3)
    assert (
        raw["images_full"].attrs["storage_contract_schema_id"]
        == SAMPLED_TRAINING_IMAGE_STORAGE_SCHEMA_ID
    )
    expected_transform = sampled_training_downsample_transform(
        source_hw=(4, 5),
        target_hw=(2, 3),
        method="nearest",
        preserve_aspect=False,
    )
    assert raw.attrs["downsample_transform"] == expected_transform
    assert raw["images_ds"].attrs["source_to_stored_transform"] == expected_transform
    np.testing.assert_array_equal(
        raw["images_full"][:, 0, 0], np.array([0, 3, 6], dtype=np.uint8)
    )
    np.testing.assert_array_equal(
        raw["images_ds"][:, 0, 0], np.array([0, 3, 6], dtype=np.uint8)
    )


def test_legacy_multi_frame_chunk_setting_fails_before_decode(
    tmp_path: Path,
    monkeypatch,
) -> None:
    video = tmp_path / "demo.mp4"
    video.write_bytes(b"placeholder")
    config = tmp_path / "import.yaml"
    config.write_text(
        "import:\n  chunk_size: 4\n  downsampled:\n    chunk_size: 8\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        import_mod,
        "probe_video_colorimetry_attrs",
        lambda path: {},
    )

    reader_opened = False

    def _unexpected_reader(*args, **kwargs):
        nonlocal reader_opened
        reader_opened = True
        raise AssertionError("NVDEC reader must not open for an invalid storage config")

    with pytest.raises(ValueError, match="fixed to complete single frames"):
        import_sampled_training_pynvvc(
            video_path=video,
            zarr_path=tmp_path / "out.zarr",
            source_frame_count=10,
            frame_step=3,
            config_path=config,
            require_cuda=False,
            reader_factory=_unexpected_reader,
        )
    assert reader_opened is False


# --- a registered training image recipe ---------------------------------------


class _LaneReader:
    """A non-square camera: 56 x 141, the lane camera's 1792 x 4512 over 32."""

    def __init__(
        self, video_path: Path, *, start_frame: int = 0, gpu_id: int = 0
    ) -> None:
        self.source_height = 56
        self.source_width = 141
        self._frames = np.random.default_rng(7).integers(
            0, 256, size=(6, 56, 141), dtype=np.uint8
        )

    def iter_frames(self):
        for frame in self._frames:
            yield torch.from_numpy(frame.copy())

    def close(self) -> None:
        pass


def _recipe_config(tmp_path: Path, extra: str = "") -> Path:
    config = tmp_path / "import.yaml"
    config.write_text(
        "import:\n  resolutions: both\n  downsampled:\n    size: [20, 20]\n"
        f"    recipe: rig_detector_letterbox_v1\n{extra}",
        encoding="utf-8",
    )
    return config


def _import_lane(tmp_path: Path, monkeypatch, config: Path, **kwargs):
    video = tmp_path / "lane.mp4"
    video.write_bytes(b"placeholder")
    monkeypatch.setattr(import_mod, "probe_video_colorimetry_attrs", lambda path: {})
    return import_sampled_training_pynvvc(
        video_path=video,
        zarr_path=tmp_path / "lane_training.zarr",
        source_frame_count=6,
        frame_step=2,
        config_path=config,
        require_cuda=False,
        reader_factory=kwargs.pop("reader_factory", _LaneReader),
        **kwargs,
    )


def test_recipe_images_are_the_registered_transform_of_the_full_frames(
    tmp_path: Path, monkeypatch
) -> None:
    from fisheye.shared.zarr.training_image_storage import (
        apply_training_image_transform,
        training_image_transform_v2,
        validate_training_image_transform,
    )

    _import_lane(
        tmp_path, monkeypatch, _recipe_config(tmp_path), allow_unproven_recipe=True
    )
    root = zarr.open_group(str(tmp_path / "lane_training.zarr"), mode="r")
    raw = root["raw_video"]
    expected = training_image_transform_v2(
        source_hw=(56, 141), target_hw=(20, 20), recipe_id="rig_detector_letterbox_v1"
    )
    assert dict(raw.attrs["downsample_transform"]) == expected
    assert dict(raw["images_ds"].attrs["source_to_stored_transform"]) == expected
    assert validate_training_image_transform(expected) == "rig_detector_letterbox_v1"
    assert raw.attrs["downsample_recipe_id"] == "rig_detector_letterbox_v1"
    assert raw.attrs["downsample_method"] == "bilinear"
    assert raw.attrs["downsample_preserve_aspect"] is True

    full, stored = np.asarray(raw["images_full"][:]), np.asarray(raw["images_ds"][:])
    assert full.shape == (3, 56, 141) and stored.shape == (3, 20, 20)
    for row in range(3):
        assert np.array_equal(
            stored[row], apply_training_image_transform(full[row], expected)
        )
    # The frame is letterboxed with the rig's pad value, not stretched or zero.
    pad_top = expected["padding_tblr"][0]
    assert pad_top > 0
    assert np.all(stored[:, :pad_top, :] == 114)
    assert np.all(stored[:, 20 - pad_top :, :] == 114)


def _mark_rig_recipe_unproven(monkeypatch) -> None:
    """Register the rig recipe as it was before Orange's fixture proved it."""
    import dataclasses

    from fisheye.shared.zarr import training_image_storage

    monkeypatch.setattr(
        training_image_storage,
        "TRAINING_IMAGE_RECIPES",
        {
            recipe_id: dataclasses.replace(recipe, proven_by_fixture=False)
            for recipe_id, recipe in training_image_storage.TRAINING_IMAGE_RECIPES.items()
        },
    )


def test_an_unproven_recipe_is_refused_before_any_decode(
    tmp_path: Path, monkeypatch
) -> None:
    _mark_rig_recipe_unproven(monkeypatch)

    def no_reader(*args, **kwargs):
        raise AssertionError("an unproven recipe reached the decoder")

    with pytest.raises(ValueError, match="has not yet reproduced"):
        _import_lane(
            tmp_path, monkeypatch, _recipe_config(tmp_path), reader_factory=no_reader
        )
    assert not (tmp_path / "lane_training.zarr").exists()


@pytest.mark.parametrize(
    "config_text,reason",
    [
        ("    recipe: made_up_v9\n", "unknown training image recipe"),
        (
            "    recipe: rig_detector_letterbox_v1\n    method: area\n",
            "contradicts recipe",
        ),
        (
            "    recipe: rig_detector_letterbox_v1\n    preserve_aspect: false\n",
            "contradicts recipe",
        ),
    ],
)
def test_a_recipe_config_that_contradicts_itself_is_refused(
    tmp_path: Path, monkeypatch, config_text: str, reason: str
) -> None:
    config = tmp_path / "import.yaml"
    config.write_text(
        "import:\n  downsampled:\n    size: [20, 20]\n" + config_text,
        encoding="utf-8",
    )

    def no_reader(*args, **kwargs):
        raise AssertionError("a refused config reached the decoder")

    with pytest.raises(ValueError, match=reason):
        _import_lane(
            tmp_path,
            monkeypatch,
            config,
            reader_factory=no_reader,
            allow_unproven_recipe=True,
        )


def test_publication_validates_a_recipe_base_and_refuses_an_unproven_one(
    tmp_path: Path, monkeypatch
) -> None:
    from fisheye.training.training_base_publication import (
        validate_sampled_training_base,
    )

    _import_lane(
        tmp_path, monkeypatch, _recipe_config(tmp_path), allow_unproven_recipe=True
    )
    path = tmp_path / "lane_training.zarr"
    plan = {"source_frame_count": 6, "frame_step": 2, "skip_tail_frames": 0}

    # The proven recipe validates without the scratch override.
    assert validate_sampled_training_base(path, **plan)["valid"] is True
    _mark_rig_recipe_unproven(monkeypatch)
    with pytest.raises(ValueError, match="has not yet reproduced"):
        validate_sampled_training_base(path, **plan)
    report = validate_sampled_training_base(path, allow_unproven_recipe=True, **plan)
    assert report["valid"] is True
    assert report["downsample_transform"]["padding_value_uint8"] == 114

    # A hand-edited pad value is not the recipe's document.
    root = zarr.open_group(str(path), mode="a")
    edited = dict(root["raw_video"].attrs["downsample_transform"])
    edited["padding_value_uint8"] = 0
    root["raw_video"].attrs["downsample_transform"] = edited
    with pytest.raises(ValueError, match="does not match the persisted image shapes"):
        validate_sampled_training_base(path, allow_unproven_recipe=True, **plan)


# --- frames chosen by an explicit list ----------------------------------------


def _import_listed(tmp_path: Path, monkeypatch, frame_list, **kwargs):
    video = tmp_path / "demo.mp4"
    video.write_bytes(b"placeholder")
    config = tmp_path / "import.yaml"
    config.write_text(
        "import:\n  resolutions: both\n  downsampled:\n    size: [2, 3]\n"
        "    method: nearest\n    preserve_aspect: false\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(import_mod, "probe_video_colorimetry_attrs", lambda path: {})
    return import_sampled_training_pynvvc(
        video_path=video,
        zarr_path=tmp_path / "listed_training.zarr",
        source_frame_count=10,
        frame_list=frame_list,
        config_path=config,
        require_cuda=False,
        reader_factory=kwargs.pop("reader_factory", _FakePynvvcReader),
        **kwargs,
    )


def test_a_frame_list_base_holds_exactly_the_listed_frames(
    tmp_path: Path, monkeypatch
) -> None:
    result = _import_listed(tmp_path, monkeypatch, [1, 4, 5, 8], skip_tail_frames=1)

    assert result.imported_frame_count == 4
    assert result.frame_step is None
    assert result.frame_selection == "explicit_frame_list"
    root = zarr.open_group(str(tmp_path / "listed_training.zarr"), mode="r")
    raw = root["raw_video"]
    assert raw["original_frame_indices"].dtype == np.dtype("int32")
    assert raw["original_frame_indices"][:].tolist() == [1, 4, 5, 8]
    # The fake video's frame N is filled with the value N.
    assert raw["images_full"][:, 0, 0].tolist() == [1, 4, 5, 8]
    assert raw["images_ds"][:, 0, 0].tolist() == [1, 4, 5, 8]
    assert raw.attrs["frame_selection"] == "explicit_frame_list"
    assert "frame_step" not in raw.attrs
    assert raw.attrs["imported_frame_count"] == 4
    assert raw.attrs["import_mode"] == "sampled"
    assert raw.attrs["decode_backend"] == "pynvvc_luma"
    payload = raw.attrs["source_video_fingerprint_payload"]
    assert payload["frame_selection"] == "explicit_frame_list"
    assert payload["selected_frame_count"] == 4
    assert "frame_step" not in payload


def test_a_fixed_step_base_is_unchanged_by_the_frame_list_option(
    tmp_path: Path, monkeypatch
) -> None:
    video = tmp_path / "demo.mp4"
    video.write_bytes(b"placeholder")
    monkeypatch.setattr(import_mod, "probe_video_colorimetry_attrs", lambda path: {})
    result = import_sampled_training_pynvvc(
        video_path=video,
        zarr_path=tmp_path / "stepped_training.zarr",
        source_frame_count=10,
        frame_step=3,
        skip_tail_frames=1,
        require_cuda=False,
        reader_factory=_FakePynvvcReader,
    )

    assert result.frame_step == 3
    assert result.frame_selection == "fixed_step"
    raw = zarr.open_group(str(tmp_path / "stepped_training.zarr"), mode="r")["raw_video"]
    assert raw.attrs["frame_step"] == 3
    assert "frame_selection" not in raw.attrs
    payload = raw.attrs["source_video_fingerprint_payload"]
    assert payload["frame_step"] == 3
    assert "frame_selection" not in payload
    assert "selected_frame_count" not in payload


@pytest.mark.parametrize(
    "plan,reason",
    [
        ({"frame_step": 3, "frame_list": [0, 3]}, "exactly one of frame_step or frame_list"),
        ({}, "exactly one of frame_step or frame_list"),
        ({"frame_list": [0, 9], "skip_tail_frames": 1}, "last frame that may be selected is 8"),
        ({"frame_list": [4, 2]}, "strictly increasing"),
    ],
)
def test_a_bad_frame_plan_is_refused_before_the_decoder_opens(
    tmp_path: Path, monkeypatch, plan: dict[str, object], reason: str
) -> None:
    video = tmp_path / "demo.mp4"
    video.write_bytes(b"placeholder")
    monkeypatch.setattr(import_mod, "probe_video_colorimetry_attrs", lambda path: {})

    def no_reader(*args, **kwargs):
        raise AssertionError("a refused frame plan reached the decoder")

    with pytest.raises(ValueError, match=reason):
        import_sampled_training_pynvvc(
            video_path=video,
            zarr_path=tmp_path / "out.zarr",
            source_frame_count=10,
            require_cuda=False,
            reader_factory=no_reader,
            **plan,
        )
    assert not (tmp_path / "out.zarr").exists()


def test_validation_holds_a_frame_list_base_to_its_list(
    tmp_path: Path, monkeypatch
) -> None:
    from fisheye.training.training_base_publication import (
        validate_sampled_training_base,
    )

    _import_listed(tmp_path, monkeypatch, [1, 4, 5, 8])
    path = tmp_path / "listed_training.zarr"
    plan = {"source_frame_count": 10, "frame_step": None, "skip_tail_frames": 0}

    report = validate_sampled_training_base(path, frame_list=[1, 4, 5, 8], **plan)
    assert report["valid"] is True
    assert report["frame_selection"] == "explicit_frame_list"
    assert report["row_count"] == 4
    assert (report["first_source_frame"], report["last_source_frame"]) == (1, 8)

    # Another list of the same length is not this base's plan.
    with pytest.raises(ValueError, match="does not equal the declared sampling plan"):
        validate_sampled_training_base(path, frame_list=[1, 4, 5, 9], **plan)
    # Nor can a list-built base pass as a fixed-step one.
    with pytest.raises(ValueError, match="must not declare raw_video frame_selection"):
        validate_sampled_training_base(
            path, source_frame_count=10, frame_step=3, skip_tail_frames=0
        )
    with pytest.raises(ValueError, match="exactly one of frame_step or frame_list"):
        validate_sampled_training_base(path, **plan)


def test_validation_refuses_a_fixed_step_base_offered_as_a_frame_list(
    tmp_path: Path, monkeypatch
) -> None:
    from fisheye.training.training_base_publication import (
        validate_sampled_training_base,
    )

    video = tmp_path / "demo.mp4"
    video.write_bytes(b"placeholder")
    monkeypatch.setattr(import_mod, "probe_video_colorimetry_attrs", lambda path: {})
    import_sampled_training_pynvvc(
        video_path=video,
        zarr_path=tmp_path / "stepped_training.zarr",
        source_frame_count=10,
        frame_step=3,
        require_cuda=False,
        reader_factory=_FakePynvvcReader,
    )

    with pytest.raises(ValueError, match="must declare raw_video frame_selection"):
        validate_sampled_training_base(
            tmp_path / "stepped_training.zarr",
            source_frame_count=10,
            frame_step=None,
            skip_tail_frames=0,
            frame_list=[0, 3, 6, 9],
        )


def test_a_frame_list_base_of_a_lane_camera_uses_the_registered_recipe(
    tmp_path: Path, monkeypatch
) -> None:
    from fisheye.shared.zarr.training_image_storage import (
        apply_training_image_transform,
        training_image_transform_v2,
    )
    from fisheye.training.training_base_publication import (
        validate_sampled_training_base,
    )

    video = tmp_path / "lane.mp4"
    video.write_bytes(b"placeholder")
    monkeypatch.setattr(import_mod, "probe_video_colorimetry_attrs", lambda path: {})
    import_sampled_training_pynvvc(
        video_path=video,
        zarr_path=tmp_path / "lane_training.zarr",
        source_frame_count=6,
        frame_list=[0, 1, 5],
        config_path=_recipe_config(tmp_path),
        require_cuda=False,
        reader_factory=_LaneReader,
        allow_unproven_recipe=True,
    )

    raw = zarr.open_group(str(tmp_path / "lane_training.zarr"), mode="r")["raw_video"]
    source = np.random.default_rng(7).integers(0, 256, size=(6, 56, 141), dtype=np.uint8)
    transform = training_image_transform_v2(
        source_hw=(56, 141), target_hw=(20, 20), recipe_id="rig_detector_letterbox_v1"
    )
    for row, frame in enumerate([0, 1, 5]):
        np.testing.assert_array_equal(raw["images_full"][row], source[frame])
        np.testing.assert_array_equal(
            raw["images_ds"][row], apply_training_image_transform(source[frame], transform)
        )
    assert raw.attrs["downsample_transform"] == transform
    report = validate_sampled_training_base(
        tmp_path / "lane_training.zarr",
        source_frame_count=6,
        frame_step=None,
        skip_tail_frames=0,
        frame_list=[0, 1, 5],
        allow_unproven_recipe=True,
    )
    assert report["valid"] is True
