"""The full-frame training-store chain: a recording with only a full-frame video.

Sealing, the base, the from-scratch box run, a person's review through the
box review backend, acceptance, the crop gate and the crops, on what the real
tools write. Nothing here starts a job or opens a registry.
"""

from __future__ import annotations

import builtins
import functools
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import zarr

from fisheye.flow import chain, probes
from fisheye.shared.acquisition_frame_clock import (
    EXTERNAL_FRAME_TABLE_SOURCE_KIND,
    import_acquisition_frame_clock,
    publish_acquisition_frame_clock,
    resolve_acquisition_frame_clock,
)
from fisheye.shared.acquisition_frame_count_proof import (
    ACQUISITION_FRAME_COUNT_PROOF_ATTR,
    CLOCK_CROSS_CHECK_ROW_COUNT_AND_FRAME_TABLE_SHA256,
    CLOCK_CROSS_CHECK_ROW_COUNT_ONLY,
    PROOF_CONTAINER_COUNT_EQUALS_FRAME_TABLE_ROWS,
    acquisition_frame_count_proof_record,
)
from fisheye.shared.coordinate_record import stamp_and_bind_persisted_coordinate_record
from fisheye.shared.detect_review_basis import recheck_accepted_review_basis, written_boxes_record
from fisheye.shared.detect_review_box_binding import (
    BOUND_BY_ACCEPTANCE,
    BOX_BINDING_ATTR,
    BOX_BINDING_SCHEMA_ID,
    BOX_BINDING_SCHEMA_VERSION,
    BOX_BINDING_STATUS_KEY,
    row_digests,
    write_box_binding_at_acceptance,
)
from fisheye.shared.pixel_frame_authority import (
    stamp_acquisition_camera_frame,
    stamp_acquisition_import_ownership,
)
from fisheye.shared.refined_detect_from_scratch import (
    FROM_SCRATCH_START_ATTR,
    FROM_SCRATCH_START_KIND,
    FromScratchStartError,
    from_scratch_start_record,
    require_from_scratch_start,
)
from fisheye.shared.sampled_training_frame_list import read_sampled_training_frame_list_document
from fisheye.shared.zarr import training_dataset_composition as composition
from fisheye.shared.zarr.detect_training_box_source import (
    BOXES_COMPARED_WITH_ACCEPTANCE,
    NamedRefinedRunError,
    admit_named_refined_detect_run,
)
from fisheye.shared.zarr.training_crop_materialization import bind_training_crop_materialization
from fisheye.training import training_base_publication as publication_mod
from fisheye.training import training_crop_materialization_publication as crop_publication
from fisheye.training.uniform_random_frame_selection import (
    UNIFORM_RANDOM_SELECTION_METHOD_ID,
    build_uniform_random_frame_list,
    select_uniform_random_frames,
)
from fisheye.tune import detect_review_backend as backend
from fisheye.utils import accept_detect_review
from fisheye.utils import import_sampled_training_pynvvc as import_mod
from fisheye.utils import publish_training_crop_materialization as crop_cli
from fisheye.utils import seal_full_frame_training_store_tasks as seal
from fisheye.utils import seal_training_store_tasks as crop_stream_seal
from fisheye.utils import start_refined_detect_from_scratch as start_tool

from tests.unit.fisheye import test_acquisition_frame_clock as lab_clock_fixtures
from tests.unit.fisheye import test_acquisition_frame_clock_external as external_clock_fixtures
from tests.unit.fisheye import test_prepare_detect_training_named_run as named_run_fixtures
from tests.unit.fisheye import test_training_store_chain as crop_stream_chain

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFINITION_PATH = REPO_ROOT / "workflows" / "chains" / "full_frame_training_store.json"
CROP_STREAM_DEFINITION_PATH = REPO_ROOT / "workflows" / "chains" / "training_store.json"
RECORDING = "2026-12-01T09-00-00Z_danionella_tank_3"
CAMERA = "2010093"
VIDEO = "video/danionella_tank_3.mp4"
FRAME_TABLE = "video/danionella_tank_3_frames.csv"
# Where the lab recorder's loaders look for a camera's frame clock.
LAB_CLOCK_TABLE = "video/danionella_tank_3_meta.csv"
VIDEO_SHA256 = hashlib.sha256(b"full-frame video").hexdigest()
FRAMES = 40
HEIGHT, WIDTH = 96, 128
CROP = 32
REASON = "Jeremy Delahanty, 2026-12-25: boxes drawn from scratch, no detector for this species"


# --- a recording with only a full-frame video ---------------------------------------


def _frame_pixels(index: int) -> np.ndarray:
    """A frame whose every pixel says where it is, so a crop can be checked."""

    y, x = np.mgrid[0:HEIGHT, 0:WIDTH]
    return ((x + 2 * y + 7 * index) % 251).astype(np.uint8)


class _FakeReader:
    """Stands in for the GPU decoder: the frames of the video, in order, from frame 0."""

    def __init__(self, video_path: Path, *, start_frame: int = 0, gpu_id: int = 0) -> None:
        assert start_frame == 0
        self.source_height, self.source_width = HEIGHT, WIDTH

    def iter_frames(self):
        for index in range(FRAMES):
            yield torch.from_numpy(_frame_pixels(index))

    def close(self) -> None:
        pass


def _external_frame_table(frames: int) -> str:
    """A frame table in the form of the other Orange version's producer profile."""

    rows = external_clock_fixtures._rows(frames)
    return external_clock_fixtures.HEADER + "\n" + "".join(
        ",".join(map(str, row)) + "\n" for row in rows)


def _publish_clock(
    root: zarr.Group, recording: Path, *, kind: str, rows: int, camera: str = CAMERA
) -> None:
    """Publish the recording's frame clock on its analysis Zarr with the real loaders.

    ``external``: from the recording's frame table, by the producer-profile
    loader an external intake uses; the clock record keeps the table's
    checksum. ``lab``: from ``<video stem>_meta.csv`` by the lab recorder's
    loader; that record keeps no checksum of its source.
    """

    if kind == "external":
        source = external_clock_fixtures._load(
            recording, recording / FRAME_TABLE, frames=rows, camera_id=camera)
        publish_acquisition_frame_clock(root, source)
        return
    assert kind == "lab"
    lab_clock_fixtures._write_clock_csv(recording / LAB_CLOCK_TABLE, frame_count=rows)
    import_acquisition_frame_clock(
        root, recording_dir=recording, camera_id=camera, video_path=recording / VIDEO,
        expected_frame_count=rows)


def _recording(
    tmp_path: Path,
    *,
    proof: str | None = "declared",
    frames: int = FRAMES,
    clock: str | None = "external",
    clock_rows: int | None = None,
    clock_camera: str = CAMERA,
    proof_table: str = FRAME_TABLE,
) -> Path:
    """A single-video recording with no crop stream, as an external intake would leave it.

    ``proof``: ``"declared"`` stamps the intake's frame-count record;
    ``"detector"`` adds the detection runs of the crop-stream chain's
    single-video fixture; ``None`` leaves the frame count with nothing behind it.

    ``clock`` is the frame clock published on the analysis Zarr
    (``_publish_clock``), or ``None`` for a recording without one; a detector
    recording gets none. ``clock_rows`` and ``clock_camera`` make a clock that
    does not fit the recording. ``proof_table`` is the file the proof declares
    as its frame table.
    """

    recording = tmp_path / "recordings" / RECORDING
    (recording / "video").mkdir(parents=True)
    (recording / VIDEO).write_bytes(b"full-frame video")
    external_rows = frames if clock_rows is None or clock != "external" else clock_rows
    (recording / FRAME_TABLE).write_text(_external_frame_table(external_rows))
    if proof_table != FRAME_TABLE:
        # Another table of the same length: not the file the clock is built from.
        (recording / proof_table).write_text(
            "frame_id\n" + "".join(f"{index}\n" for index in range(frames)))
    analysis = recording / "zarr" / f"{RECORDING}_analysis.zarr"
    root = zarr.open_group(str(analysis), mode="w", zarr_format=3)
    stat = (recording / VIDEO).stat()
    root.attrs.update({
        "recording_path": str(recording),
        "recording_id": RECORDING,
        "camera_id": CAMERA,
        "source_video": Path(VIDEO).name,
        "source_video_path": str(recording / VIDEO),
        "source_path": str(recording / VIDEO),
        "total_frames": frames,
        "source_video_metadata": {
            "source_video": Path(VIDEO).name,
            "source_path": str(recording / VIDEO),
            "width": WIDTH,
            "height": HEIGHT,
            "total_frames": frames,
            "fps": 30.0,
            "codec": "hevc",
            "pix_fmt": "yuv420p",
            "video_color_range": "tv",
            "source_video_colorimetry_source": "ffprobe_stream",
            "camera_id": CAMERA,
            "schema_id": "palette.source_video_metadata.v2",
            "layout": "single_video",
            "locator": {"kind": "recording_relative", "relative_path": VIDEO},
            "file_fingerprint": {
                "strategy": "stat_v1",
                "value": VIDEO_SHA256,
                "size_bytes": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "relocation_stable": False,
            },
        },
    })
    if proof == "detector":
        # The frame record and the full-decode proof of the other chain's fixture.
        crop_stream_chain._declare_sequential_frame_domain(root, frames=frames)
        return analysis
    node = root.require_group("analysis").require_group("acquisition_camera_frames").create_group(CAMERA)
    frame = stamp_acquisition_camera_frame(
        root, node, import_ownership=stamp_acquisition_import_ownership(root, node)
    )
    if clock is not None:
        _publish_clock(
            root, recording, kind=clock, camera=clock_camera,
            rows=frames if clock_rows is None else clock_rows)
    if proof == "declared":
        metadata = root.attrs["source_video_metadata"]
        stamp_and_bind_persisted_coordinate_record(node, acquisition_frame_count_proof_record(
            source_total_frames=frames,
            container_frame_count=frames,
            frame_table_row_count=frames,
            frame_record_ref=frame.record_ref,
            frame_record_sha256=frame.record_sha256,
            source_video_locator=metadata["locator"],
            source_video_fingerprint=metadata["file_fingerprint"],
            container_frame_count_method="ffprobe_stream_nb_frames",
            frame_table_relative_path=proof_table,
            frame_table_sha256=hashlib.sha256(
                (recording / proof_table).read_bytes()).hexdigest(),
            source_video_sha256=VIDEO_SHA256,
            method_details={"ffprobe": "7.1"},
        ), attr_name=ACQUISITION_FRAME_COUNT_PROOF_ATTR)
    return analysis


def _import_config(tmp_path: Path) -> Path:
    config = tmp_path / "import.yaml"
    config.write_text(
        "import:\n  resolutions: both\n  batch_size: 2\n  downsampled:\n"
        "    size: [48, 64]\n    method: area\n    preserve_aspect: false\n"
    )
    return config


def _seal(analysis: Path, tmp_path: Path, **chosen) -> dict:
    arguments = dict(
        campaign_dir=tmp_path / "campaign", import_config=str(_import_config(tmp_path)),
        run_tag="dan_v1", crop_roi_size=CROP, box_start_reason=REASON,
    )
    if "frame_lists" not in chosen:
        arguments.update(random_frames=6, seed=20261225)
    arguments.update(chosen)
    return seal.seal_stream(analysis, **arguments)


def _definition() -> chain.ChainDefinition:
    return chain.parse_definition(json.loads(DEFINITION_PATH.read_text()))


def _task_values(tmp_path: Path) -> dict[str, str]:
    config = SimpleNamespace(
        chain_id=seal.CHAIN_ID, definition=_definition(),
        task_path=lambda name: tmp_path / "campaign" / "tasks" / f"{name}.json")
    return chain.load_task(config, RECORDING)["values"]


def _scratch(tmp_path: Path) -> Path:
    scratch = tmp_path / "node" / "job"
    scratch.mkdir(parents=True, exist_ok=True)
    return scratch


def _step_argv(step_name: str, values: dict[str, str], tmp_path: Path) -> tuple[str, list[str]]:
    """The module and arguments the runner would start for a step, with node scratch filled in."""

    argv = chain.job_argv(_definition().step(step_name), values)
    command = argv[argv.index("--") + 1:]
    assert command[0] == "-m"
    filled = [word.replace(chain.NODE_SCRATCH_PLACEHOLDER, str(_scratch(tmp_path)))
              for word in command[2:]]
    return command[1], filled


def _publish_base(values: dict[str, str], tmp_path: Path, monkeypatch) -> None:
    """What the publish_base step runs, with the GPU decoder replaced by ``_FakeReader``."""

    module, _arguments = _step_argv("publish_base", values, tmp_path)
    assert module == "fisheye.utils.publish_sampled_training_base"
    # The fixture's video is not a video; do not start ffprobe on it.
    monkeypatch.setattr(import_mod, "probe_video_colorimetry_attrs", lambda path: {})
    monkeypatch.setattr(
        publication_mod, "import_sampled_training_pynvvc",
        functools.partial(import_mod.import_sampled_training_pynvvc, reader_factory=_FakeReader),
    )
    publication_mod.publish_sampled_training_base(
        destination=values["training_zarr"], scratch_root=_scratch(tmp_path),
        video_path=values["video_path"], source_frame_count=int(values["source_frame_count"]),
        frame_step=None, frame_list_path=values["frame_list"], skip_tail_frames=0,
        config_path=values["import_config"], camera_id=values["camera_id"],
        recording_dir=values["recording_dir"], h5_path=None, require_cuda=False,
    )


def _start_boxes(values: dict[str, str], tmp_path: Path, capsys) -> dict:
    module, arguments = _step_argv("box_start", values, tmp_path)
    assert module == "fisheye.utils.start_refined_detect_from_scratch"
    assert start_tool.main(arguments) == 0
    return json.loads(capsys.readouterr().out)


def _open_review(values: dict[str, str], monkeypatch) -> backend.DetectReviewSession:
    monkeypatch.setattr(backend.detect_review_mod, "get_environment_info", lambda **_kwargs: {})
    return backend.resolve_review_context(
        values["training_zarr"], refined_run=values["refined_run"], include_all=True)


def _accept(values: dict[str, str]) -> int:
    return accept_detect_review.main([
        values["training_zarr"], "--refined-run", values["refined_run"], "--strict",
        "--state", "approved", "--intended-use", "training", "--reviewer", "tester",
        "--selector-ineligible-candidate", "--json",
    ])


def _instances(values: dict[str, str]) -> zarr.Group:
    return zarr.open_group(values["refined_run_path"], mode="r", use_consolidated=False)["instances"]


def _keys_on_frame(values: dict[str, str], frame: int) -> list[int]:
    table = _instances(values)
    frames = np.asarray(table["frame_indices"][:])
    return [int(key) for key in np.asarray(table["instance_key"][:])[frames == frame].tolist()]


def _draw_two_boxes_stored_out_of_key_order(
    session: backend.DetectReviewSession, values: dict[str, str], position: int
) -> None:
    """Two boxes on one frame whose stored order is not their key order.

    A drawn box's key is minted from its content, so which of two boxes has
    the smaller key is chance. Draw, look, and draw again until the stored
    order (by row id) is the other way round from the key order.
    """

    for attempt in range(60):
        shift = 0.005 * attempt
        backend.apply_detection_collection(session, position=position, detections=[
            {"bbox_norm": [0.30 + shift, 0.30, 0.20, 0.20]},
            {"bbox_norm": [0.70, 0.60, 0.20, 0.20]},
        ])
        first, second = _keys_on_frame(values, int(session.review_rows[position]))
        if first > second:
            return
        backend.apply_detection_collection(session, position=position, detections=[])
    raise AssertionError("never drew two boxes out of key order")


def _review_every_frame(session: backend.DetectReviewSession, values: dict[str, str]) -> dict[str, int]:
    """A person's review: boxes on every frame but one, which is marked negative."""

    positions = {"one": 0, "two": 1, "negative": 2, "large": 3, "corner": 4, "plain": 5}
    backend.apply_detection_collection(session, position=positions["one"], detections=[
        {"bbox_norm": [0.5, 0.5, 0.125, 0.25]}])
    _draw_two_boxes_stored_out_of_key_order(session, values, positions["two"])
    backend.apply_negative_frame_decision(session, position=positions["negative"])
    # A box wider and taller than the crop.
    backend.apply_detection_collection(session, position=positions["large"], detections=[
        {"bbox_norm": [0.5, 0.5, 0.75, 0.75]}])
    # A box in the frame's top-left corner: the crop reaches outside the frame.
    backend.apply_detection_collection(session, position=positions["corner"], detections=[
        {"bbox_norm": [0.03125, 0.03125, 0.0625, 0.0625]}])
    backend.apply_detection_collection(session, position=positions["plain"], detections=[
        {"bbox_norm": [0.25, 0.75, 0.125, 0.125]}])
    return positions


def _publish_crops(values: dict[str, str], tmp_path: Path, capsys) -> dict:
    module, arguments = _step_argv("publish_crops", values, tmp_path)
    assert module == "fisheye.utils.publish_training_crop_materialization"
    assert crop_cli.main(arguments) == 0
    return json.loads(capsys.readouterr().out)


@pytest.fixture(autouse=True)
def no_registry(tmp_path: Path, monkeypatch) -> Path:
    """A registry path that must never come to exist: no step may open one."""

    guard = tmp_path / "registry_must_not_be_opened.sqlite"
    monkeypatch.setenv("PALETTE_REGISTRY_PATH", str(guard))
    monkeypatch.setenv("PALETTE_DISABLE_REGISTRY_WRITES", "1")
    return guard


# --- the definition -----------------------------------------------------------------


def test_the_definition_loads_and_every_step_has_a_registered_check() -> None:
    definition = _definition()

    assert definition.chain_id == seal.CHAIN_ID == "full_frame_training_store"
    assert [step.name for step in definition.steps] == ["publish_base", "box_start", "publish_crops"]
    assert [step.needs for step in definition.steps] == [(), ("publish_base",), ("box_start",)]
    assert [step.validator.name for step in definition.steps] == [
        "sampled_training_base", "from_scratch_refined_detect_run",
        "full_frame_training_store_crop_run"]
    # Only the crop step waits on a person, and it waits on the box review.
    assert [step.gate.name if step.gate else None for step in definition.steps] == [
        None, None, "from_scratch_detection_review_approved"]
    assert [step.destination for step in definition.steps] == [
        "training_zarr", "refined_run_path", "crop_run_path"]
    # No detector: no step runs one and no task value names one.
    assert not [key for key in definition.task_keys if "detect" in key and key != "refined_run"]
    assert not any("detection" in word for step in definition.steps for word in step.argv)
    # No crop video: the crops are cut from the store's own frames at the sealed size.
    crops = definition.step("publish_crops").argv
    assert "--sampled-images-full" in crops and "--acquisition-crop-video" not in crops
    assert crops[crops.index("--roi-size") + 1] == "{task.crop_roi_size}"
    assert "--create-artifact" not in crops


def test_the_base_step_is_the_crop_stream_chains_base_step_word_for_word() -> None:
    other = chain.parse_definition(json.loads(CROP_STREAM_DEFINITION_PATH.read_text()))
    mine, theirs = _definition().step("publish_base"), other.step("publish_base")
    assert (mine.argv, mine.validator, mine.destination) == (
        theirs.argv, theirs.validator, theirs.destination)


def test_every_option_a_step_passes_exists_on_the_real_command() -> None:
    for step in _definition().steps:
        assert step.argv[0] == "-m"
        shown = subprocess.run(
            [sys.executable, "-m", step.argv[1], "--help"],
            capture_output=True, text=True, check=True,
            env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
        ).stdout
        options = [word for word in step.argv[2:] if word.startswith("--")]
        assert options, step.name
        assert [word for word in options if word not in shown] == [], step.name


# --- the random frames ----------------------------------------------------------------


def test_random_frames_are_the_same_for_a_seed_and_differ_for_another() -> None:
    chosen = select_uniform_random_frames(source_frame_count=1_588_695, count=400, seed=7)

    assert chosen == select_uniform_random_frames(source_frame_count=1_588_695, count=400, seed=7)
    assert len(chosen) == len(set(chosen)) == 400
    assert chosen == sorted(chosen) and 0 <= chosen[0] and chosen[-1] < 1_588_695
    other = select_uniform_random_frames(source_frame_count=1_588_695, count=400, seed=8)
    assert other != chosen and len(set(other) & set(chosen)) < 5
    # Over the whole recording, not its start: every tenth of the video is drawn from.
    assert {frame * 10 // 1_588_695 for frame in chosen} == set(range(10))
    # The draw is written out in the module; these values pin it.
    assert select_uniform_random_frames(source_frame_count=1000, count=5, seed=1) == (
        select_uniform_random_frames(source_frame_count=1000, count=5, seed=1))
    assert select_uniform_random_frames(source_frame_count=5, count=5, seed=3) == [0, 1, 2, 3, 4]


def test_the_draw_is_the_one_the_module_describes() -> None:
    """Version 1 of the method, worked by hand from its description."""

    total, count, seed = 1000, 5, 1
    limit = (1 << 64) - ((1 << 64) % total)
    expected: set[int] = set()
    draw = 0
    while len(expected) < count:
        digest = hashlib.sha256(
            b"palette.uniform_random_frames.v1\x00" + str(seed).encode() + b"\x00" + str(draw).encode()
        ).digest()
        value = int.from_bytes(digest[:8], "big")
        draw += 1
        if value < limit:
            expected.add(value % total)
    assert select_uniform_random_frames(
        source_frame_count=total, count=count, seed=seed) == sorted(expected)


def test_the_random_frame_list_is_the_form_a_supplied_list_takes(tmp_path: Path) -> None:
    document = build_uniform_random_frame_list(source_frame_count=400, count=12, seed=5)

    path = tmp_path / "random.frames.json"
    path.write_text(json.dumps(document))
    read = read_sampled_training_frame_list_document(path)
    assert read.schema_version == 2 and len(read.source_frame_indices) == 12
    assert read.selection == {
        "method_id": UNIFORM_RANDOM_SELECTION_METHOD_ID,
        "method_version": 1,
        "source_frame_count": 400,
        "parameters": {"count": 12, "seed": 5},
        "sampling": "uniform_without_replacement_over_every_frame",
        "counts": {"selected": 12},
    }
    # The other sealer's supplied-list path reads it as it reads any list.
    merged = crop_stream_seal.build_supplied_frame_list([path], source_frame_count=400)
    assert merged["source_frame_indices"] == list(read.source_frame_indices)


@pytest.mark.parametrize("arguments,reason", [
    (dict(source_frame_count=10, count=11, seed=1), "the video has 10 frames"),
    (dict(source_frame_count=10, count=0, seed=1), "must be positive"),
    (dict(source_frame_count=0, count=1, seed=1), "source_frame_count must be positive"),
    (dict(source_frame_count=10, count=2, seed=-1), "seed must not be negative"),
    (dict(source_frame_count=10, count=2, seed=1.5), "seed must be a whole number"),
])
def test_a_random_choice_that_cannot_be_made_is_refused(arguments: dict, reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        select_uniform_random_frames(**arguments)


# --- sealing --------------------------------------------------------------------------


def test_a_sealed_task_is_exactly_this_and_loads_in_the_chain(tmp_path: Path) -> None:
    analysis = _recording(tmp_path)
    recording = tmp_path / "recordings" / RECORDING
    # Beside the analysis Zarr: the lock file its clock's publication left.
    zarr_folder_before = sorted(path.name for path in (recording / "zarr").iterdir())
    assert analysis.name in zarr_folder_before

    result = _seal(analysis, tmp_path)

    store = recording / "zarr" / f"{RECORDING}_training.zarr"
    campaign = tmp_path / "campaign"
    frame_list = campaign / "frame_lists" / f"{RECORDING}.frames.json"
    task = json.loads((campaign / "tasks" / f"{RECORDING}.json").read_text())
    node = zarr.open_group(str(analysis), mode="r", use_consolidated=False)[
        f"analysis/acquisition_camera_frames/{CAMERA}"]
    assert task["values"] == {
        "recording_dir": str(recording),
        "camera_id": CAMERA,
        "training_zarr": str(store),
        "video_path": str(recording / VIDEO),
        "source_frame_count": str(FRAMES),
        "frame_count_proof": PROOF_CONTAINER_COUNT_EQUALS_FRAME_TABLE_ROWS,
        "frame_count_proof_sha256": node.attrs[f"{ACQUISITION_FRAME_COUNT_PROOF_ATTR}_sha256"],
        # The proof's table is the file the recording's clock was built from.
        "frame_count_proof_clock_cross_check": CLOCK_CROSS_CHECK_ROW_COUNT_AND_FRAME_TABLE_SHA256,
        # As the proof declares it; sealing does not read the video.
        "source_video_sha256_declared": VIDEO_SHA256,
        "import_config": str(tmp_path / "import.yaml"),
        "frame_list": str(frame_list),
        "frame_list_sha256": hashlib.sha256(frame_list.read_bytes()).hexdigest(),
        "refined_run": "refined_detect_from_scratch_dan_v1",
        "refined_run_path": str(store / "refined_detect_runs" / "refined_detect_from_scratch_dan_v1"),
        "box_start_reason": REASON,
        "crop_run": "crop_full_frame_32_dan_v1",
        "crop_run_path": str(store / "crop_runs" / "crop_full_frame_32_dan_v1"),
        "crop_roi_size": "32",
    }
    assert set(task["values"]) == set(_definition().task_keys)
    assert _task_values(tmp_path) == task["values"]
    assert result["task_sha256"] == task["task_sha256"]
    assert (result["frames"], result["random_frames_seed"]) == (6, 20261225)
    # The frame list says how it was drawn, so it can be drawn again.
    document = read_sampled_training_frame_list_document(frame_list)
    assert document.selection["parameters"] == {"count": 6, "seed": 20261225}
    assert list(document.source_frame_indices) == select_uniform_random_frames(
        source_frame_count=FRAMES, count=6, seed=20261225)
    # Nothing was written into the recording.
    assert not store.exists()
    assert sorted(path.name for path in (recording / "zarr").iterdir()) == zarr_folder_before
    # The other chain's runner refuses it: a task belongs to one chain.
    other = chain.parse_definition(json.loads(CROP_STREAM_DEFINITION_PATH.read_text()))
    with pytest.raises(ValueError, match="task is for chain 'full_frame_training_store'"):
        chain.load_task(SimpleNamespace(
            chain_id="training_store", definition=other,
            task_path=lambda name: campaign / "tasks" / f"{name}.json"), RECORDING)


def test_sealing_again_is_a_no_op_and_another_seed_is_refused(tmp_path: Path) -> None:
    analysis = _recording(tmp_path)
    first = _seal(analysis, tmp_path)
    assert _seal(analysis, tmp_path) == first
    with pytest.raises(FileExistsError, match="already exists with different content"):
        _seal(analysis, tmp_path, seed=1)
    with pytest.raises(FileExistsError, match="already exists with different content"):
        _seal(analysis, tmp_path, crop_roi_size=64)


def test_a_recording_that_already_has_a_training_store_is_refused_at_sealing(tmp_path: Path) -> None:
    analysis = _recording(tmp_path)
    analysis.with_name(f"{RECORDING}_training.zarr").mkdir()
    with pytest.raises(FileExistsError, match="already has a training store that no task"):
        _seal(analysis, tmp_path)
    assert not (tmp_path / "campaign").exists()


def test_supplied_frame_lists_are_taken_as_in_the_other_sealer(tmp_path: Path) -> None:
    analysis = _recording(tmp_path)
    picked = crop_stream_chain._frame_list(tmp_path / "picked.json", [3, 17, 39])

    result = _seal(analysis, tmp_path, frame_lists=[picked])

    assert result["frames"] == 3 and result["supplied_frame_lists"] == 1
    document = read_sampled_training_frame_list_document(Path(_task_values(tmp_path)["frame_list"]))
    assert document.source_frame_indices == (3, 17, 39)
    assert document.selection["method_id"] == crop_stream_seal.SUPPLIED_FRAME_LISTS_METHOD_ID
    with pytest.raises(ValueError, match="does not fit this video"):
        seal.seal_stream(
            analysis, campaign_dir=tmp_path / "other", import_config="x.yaml", run_tag="dan_v1",
            crop_roi_size=CROP, box_start_reason=REASON,
            frame_lists=[crop_stream_chain._frame_list(tmp_path / "late.json", [3, FRAMES])])


@pytest.mark.parametrize("chosen,reason", [
    (dict(random_frames=None, seed=None), "Choose the frames one way"),
    (dict(seed=None), "Random frames need a seed"),
    (dict(crop_roi_size=8), "at least 16 pixels"),
    (dict(crop_roi_size=True), "at least 16 pixels"),
    (dict(box_start_reason="  "), "why the boxes are drawn from scratch"),
])
def test_a_decision_that_is_not_stated_is_refused_before_anything_is_sealed(
    tmp_path: Path, chosen: dict, reason: str
) -> None:
    analysis = _recording(tmp_path)
    with pytest.raises(ValueError, match=reason):
        _seal(analysis, tmp_path, **chosen)
    assert not (tmp_path / "campaign").exists()


def test_the_command_takes_one_way_of_choosing_frames(tmp_path: Path, capsys) -> None:
    analysis = _recording(tmp_path)
    base = ["--campaign-dir", str(tmp_path / "campaign"), "--analysis-zarr", str(analysis),
            "--import-config", "configs/fisheye/import_batman_training_canary.yaml",
            "--run-tag", "dan_v1", "--crop-size", "896", "--box-start-reason", REASON]
    picked = crop_stream_chain._frame_list(tmp_path / "picked.json", [3, 17])
    for extra in ([], ["--random-frames", "6"], ["--frame-list", str(picked), "--seed", "1"],
                  ["--random-frames", "6", "--seed", "1", "--frame-list", str(picked)]):
        with pytest.raises(SystemExit):
            seal.main(base + extra)
    with pytest.raises(SystemExit):
        seal.main([*base[:5], "configs/fisheye/no_such_config.yaml", *base[6:],
                   "--random-frames", "6", "--seed", "1"])
    assert not (tmp_path / "campaign").exists()
    capsys.readouterr()

    assert seal.main(base + ["--random-frames", "6", "--seed", "1"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["chain_id"] == "full_frame_training_store"
    assert _task_values(tmp_path)["crop_roi_size"] == "896"
    assert _task_values(tmp_path)["crop_run"] == "crop_full_frame_896_dan_v1"


def _node(analysis: Path) -> zarr.Group:
    return zarr.open_group(str(analysis), mode="r+", use_consolidated=False)[
        f"analysis/acquisition_camera_frames/{CAMERA}"]


def _restamp_proof(analysis: Path, **changes) -> None:
    node = _node(analysis)
    record = dict(node.attrs[ACQUISITION_FRAME_COUNT_PROOF_ATTR])
    for name, value in changes.items():
        if isinstance(value, dict) and isinstance(record.get(name), dict):
            record[name] = {**record[name], **value}
        elif value is None:
            record.pop(name)
        else:
            record[name] = value
    stamp_and_bind_persisted_coordinate_record(
        node, record, attr_name=ACQUISITION_FRAME_COUNT_PROOF_ATTR)


def _edit_proof_without_its_digest(analysis: Path) -> None:
    node = _node(analysis)
    record = dict(node.attrs[ACQUISITION_FRAME_COUNT_PROOF_ATTR])
    record["source_total_frames"] = FRAMES + 1
    node.attrs[ACQUISITION_FRAME_COUNT_PROOF_ATTR] = record


def _change_the_frame_table(analysis: Path) -> None:
    table = analysis.parents[1] / FRAME_TABLE
    table.write_text(table.read_text() + f"{FRAMES}\n")


def _remove_the_frame_table(analysis: Path) -> None:
    (analysis.parents[1] / FRAME_TABLE).unlink()


@pytest.mark.parametrize("change,reason", [
    (_edit_proof_without_its_digest, "acquisition_frame_count_proof does not verify"),
    (lambda analysis: _restamp_proof(analysis, proof="somebody_counted_them"), "not a known method"),
    (lambda analysis: _restamp_proof(analysis, decoded_count=True), "decoded_count must be false"),
    # A well-formed proof of another frame count: its three counts agree.
    (lambda analysis: _restamp_proof(
        analysis, source_total_frames=FRAMES - 1, container_frame_count={"value": FRAMES - 1},
        frame_table={"row_count": FRAMES - 1}),
     f"source_total_frames is {FRAMES - 1}, expected {FRAMES}"),
    (lambda analysis: _restamp_proof(analysis, source_total_frames=FRAMES - 1),
     f"the container's frame count is {FRAMES}, but source_total_frames is {FRAMES - 1}"),
    (lambda analysis: _restamp_proof(analysis, container_frame_count={"value": FRAMES - 1}),
     f"the container's frame count is {FRAMES - 1}"),
    (lambda analysis: _restamp_proof(analysis, frame_table={"row_count": FRAMES + 2}),
     f"the frame table has {FRAMES + 2} rows"),
    (lambda analysis: _restamp_proof(analysis, frame_table={"first_frame_id": 1}),
     "not declared contiguous from 0"),
    (lambda analysis: _restamp_proof(analysis, frame_table={"frame_ids_contiguous": False}),
     "not declared contiguous from 0"),
    (lambda analysis: _restamp_proof(
        analysis, frame_table={"locator": {"kind": "recording_relative", "relative_path": "../x.csv"}}),
     "must be a recording-relative path"),
    (lambda analysis: _restamp_proof(
        analysis, acquisition_camera_frame={"record_sha256": "0" * 64}),
     "acquisition_camera_frame is"),
    (lambda analysis: _restamp_proof(
        analysis, source_video_locator={"relative_path": "video/another.mp4"}),
     "source_video_locator is"),
    (lambda analysis: _restamp_proof(analysis, source_video_fingerprint={"size_bytes": 1}),
     "source_video_fingerprint is"),
    (lambda analysis: _restamp_proof(analysis, source_video_sha256="not-a-digest"),
     "source_video_sha256 is not 64 lowercase hex"),
    (lambda analysis: _restamp_proof(analysis, source_video_sha256=None),
     r"missing \['source_video_sha256'\]"),
    (lambda analysis: _restamp_proof(analysis, container_frame_count={"method": "counted_by_eye"}),
     "container_frame_count.method 'counted_by_eye' is not a known method"),
    (lambda analysis: _restamp_proof(analysis, counted_by="hand"), r"unknown \['counted_by'\]"),
    (lambda analysis: _restamp_proof(analysis, frame_table=None), r"missing \['frame_table'\]"),
    (_change_the_frame_table, "not the declared"),
    (_remove_the_frame_table, "is not a file inside the recording"),
])
def test_a_declared_frame_count_that_does_not_hold_is_refused(tmp_path: Path, change, reason) -> None:
    analysis = _recording(tmp_path)
    change(analysis)
    with pytest.raises(ValueError, match=reason):
        _seal(analysis, tmp_path)
    assert not (tmp_path / "campaign").exists()


def test_a_frame_count_with_nothing_behind_it_is_refused(tmp_path: Path) -> None:
    analysis = _recording(tmp_path, proof=None)
    with pytest.raises(ValueError, match="has nothing behind its frame count of 40 .* it has no "
                                         "detection run, and the recording declares no frame-count proof"):
        _seal(analysis, tmp_path)
    assert not (tmp_path / "campaign").exists()


def test_the_optional_field_of_the_declared_proof_may_be_left_out(tmp_path: Path) -> None:
    analysis = _recording(tmp_path)
    _restamp_proof(analysis, method_details=None)
    assert _seal(analysis, tmp_path)["frame_count_proof"] == PROOF_CONTAINER_COUNT_EQUALS_FRAME_TABLE_ROWS


# --- the declared proof against the recording's published frame clock -------------------


def _clock(analysis: Path):
    return resolve_acquisition_frame_clock(
        zarr.open_group(str(analysis), mode="r", use_consolidated=False), required=True)


def test_a_proof_whose_table_the_external_clock_was_built_from_is_held_to_its_checksum(
    tmp_path: Path,
) -> None:
    analysis = _recording(tmp_path)
    clock = _clock(analysis)
    table_sha256 = hashlib.sha256(
        (tmp_path / "recordings" / RECORDING / FRAME_TABLE).read_bytes()).hexdigest()
    assert clock.record["source"]["kind"] == EXTERNAL_FRAME_TABLE_SOURCE_KIND
    assert clock.record["clock_semantic_evidence"]["frame_table"]["sha256"] == table_sha256
    assert clock.row_count == FRAMES

    result = _seal(analysis, tmp_path)

    assert result["frame_count_proof_clock_cross_check"] == (
        CLOCK_CROSS_CHECK_ROW_COUNT_AND_FRAME_TABLE_SHA256)
    assert _task_values(tmp_path)["frame_count_proof_clock_cross_check"] == (
        CLOCK_CROSS_CHECK_ROW_COUNT_AND_FRAME_TABLE_SHA256)


def test_against_a_lab_recorder_clock_the_proof_is_held_to_the_row_count_only(
    tmp_path: Path,
) -> None:
    analysis = _recording(tmp_path, clock="lab", proof_table="video/frame_ids.csv")
    clock = _clock(analysis)
    # The lab recorder's clock record keeps no checksum of the file it was built from.
    assert clock.record["source"]["kind"] == "orange_camera_metadata_csv"
    assert "frame_table" not in clock.record["clock_semantic_evidence"]
    assert clock.row_count == FRAMES

    result = _seal(analysis, tmp_path)

    assert result["frame_count_proof_clock_cross_check"] == CLOCK_CROSS_CHECK_ROW_COUNT_ONLY
    values = _task_values(tmp_path)
    assert values["frame_count_proof_clock_cross_check"] == CLOCK_CROSS_CHECK_ROW_COUNT_ONLY
    assert values["source_video_sha256_declared"] == VIDEO_SHA256


def test_a_recording_with_a_declared_proof_and_no_published_clock_is_refused_by_name(
    tmp_path: Path,
) -> None:
    analysis = _recording(tmp_path, clock=None)
    with pytest.raises(ValueError, match=(
            f"recording {RECORDING} has no detection run, and a declared frame-count proof "
            "cannot be cross-checked: the recording has no published acquisition frame "
            "clock that resolves \\(Missing analysis/acquisition_frame_clock_runs")):
        _seal(analysis, tmp_path)
    assert not (tmp_path / "campaign").exists()


def _unbind_the_clock(analysis: Path) -> None:
    root = zarr.open_group(str(analysis), mode="r+", use_consolidated=False)
    root.attrs["acquisition_frame_clock_sha256"] = "0" * 64


def _mark_the_clock_unavailable(analysis: Path) -> None:
    root = zarr.open_group(str(analysis), mode="r+", use_consolidated=False)
    root.attrs["acquisition_frame_clock_available"] = False


@pytest.mark.parametrize("change,reason", [
    (_unbind_the_clock, "Root acquisition_frame_clock_sha256 does not bind"),
    (_mark_the_clock_unavailable, "does not mark the selected acquisition frame clock available"),
])
def test_a_published_clock_that_does_not_resolve_is_refused(tmp_path: Path, change, reason) -> None:
    analysis = _recording(tmp_path)
    change(analysis)
    with pytest.raises(ValueError, match=f"recording {RECORDING} .* cannot be cross-checked.*{reason}"):
        _seal(analysis, tmp_path)
    assert not (tmp_path / "campaign").exists()


@pytest.mark.parametrize("clock", ["external", "lab"])
def test_a_clock_with_another_row_count_than_the_proofs_table_is_refused(
    tmp_path: Path, clock: str
) -> None:
    analysis = _recording(
        tmp_path, clock=clock, clock_rows=FRAMES + 1, proof_table="video/frame_ids.csv")
    assert _clock(analysis).row_count == FRAMES + 1
    with pytest.raises(ValueError, match=(
            f"the frame table is declared to have {FRAMES} rows, but the recording's "
            f"published frame clock has {FRAMES + 1}")):
        _seal(analysis, tmp_path)
    assert not (tmp_path / "campaign").exists()


def test_an_external_clock_built_from_another_file_than_the_proofs_table_is_refused(
    tmp_path: Path,
) -> None:
    # The same number of rows, and not the file the clock was built from.
    analysis = _recording(tmp_path, proof_table="video/frame_ids.csv")
    clock_table = _clock(analysis).record["clock_semantic_evidence"]["frame_table"]["sha256"]
    declared = hashlib.sha256(
        (tmp_path / "recordings" / RECORDING / "video/frame_ids.csv").read_bytes()).hexdigest()
    with pytest.raises(ValueError, match=(
            f"the frame table is declared with sha256 {declared}, but the recording's "
            f"published frame clock was built from a file with sha256 {clock_table}")):
        _seal(analysis, tmp_path)
    assert not (tmp_path / "campaign").exists()


def test_a_clock_of_another_camera_is_refused(tmp_path: Path) -> None:
    analysis = _recording(tmp_path, clock_camera="2010094")
    with pytest.raises(ValueError, match=(
            f"recording {RECORDING}'s published acquisition frame clock is of camera "
            f"'2010094', not '{CAMERA}'")):
        _seal(analysis, tmp_path)
    assert not (tmp_path / "campaign").exists()


def test_the_videos_checksum_is_carried_from_the_proof_and_the_video_is_not_read(
    tmp_path: Path, monkeypatch
) -> None:
    """Sealing records what the intake declared; it does not hash the video."""

    analysis = _recording(tmp_path)
    video = tmp_path / "recordings" / RECORDING / VIDEO
    declared = "ab" * 32
    assert declared != hashlib.sha256(video.read_bytes()).hexdigest()
    _restamp_proof(analysis, source_video_sha256=declared)
    opened: list[str] = []
    real_path_open, real_open = Path.open, builtins.open

    def watched_path_open(self, *args, **kwargs):
        opened.append(str(self))
        return real_path_open(self, *args, **kwargs)

    def watched_open(file, *args, **kwargs):
        opened.append(str(file))
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(Path, "open", watched_path_open)
    monkeypatch.setattr(builtins, "open", watched_open)
    _seal(analysis, tmp_path)
    monkeypatch.undo()

    # A declared checksum that is not the file's is sealed as declared.
    assert _task_values(tmp_path)["source_video_sha256_declared"] == declared
    assert str(video) not in opened and str(video.resolve()) not in opened
    # The frame table, which the reader does hash, was opened.
    assert [path for path in opened if path.endswith(FRAME_TABLE)]


def test_a_recording_with_detection_runs_is_held_to_the_full_decode_proof(tmp_path: Path) -> None:
    """The declared proof is for a recording with no detection run, and never replaces the stronger one."""

    analysis = _recording(tmp_path, proof="detector")
    result = _seal(analysis, tmp_path)
    assert result["frame_count_proof"] == seal.FRAME_COUNT_PROOF_DETECTION_RUN
    raw = zarr.open_group(str(analysis), mode="r", use_consolidated=False)[
        f"detect_runs/{crop_stream_chain.SINGLE_RAW_DETECT}"]
    values = _task_values(tmp_path)
    assert values["frame_count_proof_sha256"] == raw.attrs["detection_acquisition_frame_mapping_sha256"]
    # No declared proof was read: no clock cross-check and no declared video checksum.
    assert values["frame_count_proof_clock_cross_check"] == "not_applied_detection_run_full_decode"
    assert values["source_video_sha256_declared"] == "not_declared_detection_run_full_decode"
    assert result["frame_count_proof_clock_cross_check"] == "not_applied_detection_run_full_decode"

    # With its detection runs unusable it is refused, even if a declared proof is added.
    other = tmp_path / "other"
    analysis = _recording(other, proof="detector")
    root = zarr.open_group(str(analysis), mode="r+", use_consolidated=False)
    node = root[f"analysis/acquisition_camera_frames/{CAMERA}"]
    metadata = root.attrs["source_video_metadata"]
    table = (other / "recordings" / RECORDING / FRAME_TABLE).read_bytes()
    stamp_and_bind_persisted_coordinate_record(node, acquisition_frame_count_proof_record(
        source_total_frames=FRAMES,
        container_frame_count=FRAMES,
        frame_table_row_count=FRAMES,
        frame_record_ref=f"/analysis/acquisition_camera_frames/{CAMERA}@acquisition_camera_frame",
        frame_record_sha256=node.attrs["acquisition_camera_frame_sha256"],
        source_video_locator=metadata["locator"],
        source_video_fingerprint=metadata["file_fingerprint"],
        source_video_sha256=VIDEO_SHA256,
        container_frame_count_method="ffprobe_stream_nb_frames",
        frame_table_relative_path=FRAME_TABLE,
        frame_table_sha256=hashlib.sha256(table).hexdigest(),
    ), attr_name=ACQUISITION_FRAME_COUNT_PROOF_ATTR)
    crop_stream_chain._drop_mapping(analysis)
    with pytest.raises(ValueError, match="has no detection_acquisition_frame_mapping"):
        _seal(analysis, other)
    assert not (other / "campaign").exists()


def test_a_recording_with_a_crop_stream_is_sent_to_the_other_sealer(tmp_path: Path) -> None:
    analysis = crop_stream_chain._single_video_recording(tmp_path)
    with pytest.raises(ValueError, match="has an acquisition crop stream .* Seal it with "
                                         "fisheye.utils.seal_training_store_tasks"):
        seal.seal_stream(
            analysis, campaign_dir=tmp_path / "campaign", import_config="x.yaml",
            run_tag="aug_v1", crop_roi_size=CROP, box_start_reason=REASON, random_frames=6, seed=1)
    assert not (tmp_path / "campaign").exists()


def test_a_recording_whose_video_is_a_collection_is_refused(tmp_path: Path) -> None:
    analysis = crop_stream_chain._recording(tmp_path)
    with pytest.raises(ValueError, match="is not a single_video recording"):
        seal.seal_stream(
            analysis, campaign_dir=tmp_path / "campaign", import_config="x.yaml",
            run_tag="nov_v1", crop_roi_size=CROP, box_start_reason=REASON, random_frames=6, seed=1)
    assert not (tmp_path / "campaign").exists()


def test_a_recording_without_its_frame_domain_is_refused(tmp_path: Path) -> None:
    analysis = _recording(tmp_path)
    root = zarr.open_group(str(analysis), mode="r+", use_consolidated=False)
    del root["analysis"]
    with pytest.raises(ValueError, match="declares no acquisition frame domain"):
        _seal(analysis, tmp_path)
    assert not (tmp_path / "campaign").exists()


def test_the_crop_stream_sealer_still_refuses_a_recording_without_a_crop_stream(tmp_path: Path) -> None:
    """The other sealer is unchanged: it needs the crop ledger and the detector proof."""

    analysis = _recording(tmp_path)
    with pytest.raises(ValueError, match="Analysis Zarr has no acquisition crop stream"):
        crop_stream_seal.stream_facts(analysis)


# --- the from-scratch box run ----------------------------------------------------------


def _store_with_base(tmp_path: Path, monkeypatch) -> dict[str, str]:
    _seal(_recording(tmp_path), tmp_path)
    values = _task_values(tmp_path)
    _publish_base(values, tmp_path, monkeypatch)
    return values


def test_a_from_scratch_run_is_complete_empty_and_says_why(
    tmp_path: Path, monkeypatch, no_registry: Path, capsys
) -> None:
    values = _store_with_base(tmp_path, monkeypatch)
    store = Path(values["training_zarr"])
    run = values["refined_run"]

    # A dry run writes nothing.
    assert start_tool.main([str(store), "--run-name", run, "--reason", REASON]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "would_write"
    assert not (store / "refined_detect_runs").exists()

    report = _start_boxes(values, tmp_path, capsys)

    assert (report["status"], report["boxes"], report["frames_without_boxes"]) == ("written", 0, 6)
    root = zarr.open_group(str(store), mode="r", use_consolidated=False)
    group = root[f"refined_detect_runs/{run}"]
    assert group.attrs[FROM_SCRATCH_START_ATTR] == {
        "schema_id": "palette.refined_detect_from_scratch_start",
        "schema_version": 1,
        "start": FROM_SCRATCH_START_KIND,
        "review_state": "unreviewed_candidate",
        "detector_run": None,
        "reason": REASON,
        "box_count_at_start": 0,
        "frame_count": 6,
    }
    # Complete, a candidate, never selected, and not reviewed.
    assert group.attrs["palette_run_completion_status"] == "complete"
    assert group.attrs["stage_selector_eligible"] is False
    for selector in ("latest", "latest_complete", "authoritative_run"):
        assert selector not in root["refined_detect_runs"].attrs
    for absent in ("source_detect_run", "source_detect_path", "detect_review_status",
                   "detect_frame_review_contract"):
        assert absent not in group.attrs
    assert "detect_runs" not in root and "detect_frame_decision_runs" not in root
    # An empty keyed table, with the camera frame as the boxes' reference.
    instances = group["instances"]
    assert instances["frame_indices"].shape == (0,)
    assert instances["instance_key"].shape == (0,) and instances["instance_key"].dtype == np.uint64
    assert instances["bbox_norm_coords"].shape == (0, 4)
    assert np.asarray(instances["frame_counts"][:]).tolist() == [0] * 6
    assert (instances.attrs["bbox_norm_reference_width"],
            instances.attrs["bbox_norm_reference_height"]) == (WIDTH, HEIGHT)
    assert group["source_detections/source_detect_row_index"].shape == (0,)
    # The run's own provenance names the tool and no input.
    provenance = group.attrs["run_provenance"]
    assert provenance["command"] == "start_refined_detect_from_scratch"
    assert provenance["input_artifacts"] == [] and provenance["input_run_ids"] == {}
    # The step's check holds, and a second start is refused.
    assert len(probes.from_scratch_refined_detect_run(values)) == 64
    with pytest.raises(ValueError, match="already exists"):
        start_tool.start_refined_detect_from_scratch(store, run_name=run, reason=REASON, apply=True)
    with pytest.raises(probes.ProbeNotSatisfied, match="not started for the reason the task sealed"):
        probes.from_scratch_refined_detect_run({**values, "box_start_reason": "another reason"})
    assert not no_registry.exists()


def test_a_start_that_cannot_be_made_leaves_nothing_behind(tmp_path: Path, monkeypatch) -> None:
    values = _store_with_base(tmp_path, monkeypatch)
    store = Path(values["training_zarr"])

    with pytest.raises(FromScratchStartError, match="needs a reason"):
        start_tool.start_refined_detect_from_scratch(store, run_name="run", reason=" ", apply=True)

    def refuse(*_args, **_kwargs):
        raise RuntimeError("the writer failed")

    monkeypatch.setattr(start_tool, "write_curated_refined_detect_surfaces", refuse)
    with pytest.raises(RuntimeError, match="the writer failed"):
        start_tool.start_refined_detect_from_scratch(store, run_name="run", reason=REASON, apply=True)
    assert not (store / "refined_detect_runs").exists()

    # A store that review has already been accepted on takes no new candidate.
    zarr.open_group(str(store), mode="r+", use_consolidated=False).attrs["stage_selector_eligible"] = True
    with pytest.raises(ValueError, match="not a selector-ineligible training candidate"):
        start_tool.start_refined_detect_from_scratch(store, run_name="run", reason=REASON, apply=True)


def test_the_box_review_backend_opens_the_empty_run_with_every_frame_undecided(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    values = _store_with_base(tmp_path, monkeypatch)
    _start_boxes(values, tmp_path, capsys)

    session = _open_review(values, monkeypatch)

    # A set of boxes per frame, not one box per frame.
    assert session.review_axis == "frame_instances"
    assert session.review_rows.tolist() == [0, 1, 2, 3, 4, 5]
    # What the person sees is the downsampled frame; boxes are in camera-frame terms.
    assert (session.height, session.width) == (48, 64)
    assert (session.source_height, session.source_width) == (HEIGHT, WIDTH)
    guard = backend.detect_frame_review_completion_guard(session)
    assert (guard["ready"], guard["unresolved_frame_count"], guard["positive_frame_count"]) == (False, 6, 0)
    frame = backend.load_frame_payload(session, 0)
    assert (frame["detection_count"], frame["frame_label_state"]) == (0, "unreviewed")
    # An empty frame is not decided by saving nothing.
    with pytest.raises(ValueError, match="Use Mark negative"):
        backend.apply_detection_collection(session, position=0, detections=[])
    # Opening the run for review is what declares the frame-review contract.
    group = zarr.open_group(values["refined_run_path"], mode="r", use_consolidated=False)
    assert group.attrs["detect_frame_review_contract"] == "palette.detect_frame_review.v1"
    # Nothing can be accepted or cropped yet.
    assert _accept(values) == 1
    assert "unresolved frames" in capsys.readouterr().out
    with pytest.raises(probes.ProbeNotSatisfied, match="must be approved"):
        probes.from_scratch_detection_review_approved(values)


# --- sealed to crops --------------------------------------------------------------------


def test_a_recording_with_only_a_full_frame_video_goes_from_sealing_to_crops(
    tmp_path: Path, monkeypatch, no_registry: Path, capsys
) -> None:
    result = _seal(_recording(tmp_path), tmp_path)
    assert result["frame_count_proof"] == PROOF_CONTAINER_COUNT_EQUALS_FRAME_TABLE_ROWS
    values = _task_values(tmp_path)
    store = Path(values["training_zarr"])
    source_frames = select_uniform_random_frames(source_frame_count=FRAMES, count=6, seed=20261225)

    # publish_base: absent until the step runs, then exactly the sealed frames.
    with pytest.raises(probes.ProbeNotSatisfied, match="training store is absent"):
        probes.sampled_training_base(values)
    _publish_base(values, tmp_path, monkeypatch)
    assert len(probes.sampled_training_base(values)) == 64
    root = zarr.open_group(str(store), mode="r", use_consolidated=False)
    assert np.asarray(root["raw_video/original_frame_indices"][:]).tolist() == source_frames
    for row, frame in enumerate(source_frames):
        assert np.array_equal(root["raw_video/images_full"][row], _frame_pixels(frame))
    # The base keeps how its frames were chosen.
    record = root.attrs["sampled_training_base_publication"]["run_provenance"]["params"]
    assert record["frame_list_selection"]["parameters"] == {"count": 6, "seed": 20261225}
    # This recording has no frame-clock file where the base publisher looks
    # (a manifest-declared one, <video stem>_meta.csv, recording_frame_index.parquet),
    # so the base says it has no clock. It does not make one up.
    assert root.attrs["acquisition_frame_clock_available"] is False
    assert root.attrs["acquisition_frame_clock_status"] == "unavailable_no_camera_clock_source"

    # box_start: absent, then a from-scratch run.
    with pytest.raises(probes.ProbeNotSatisfied, match="box run is absent"):
        probes.from_scratch_refined_detect_run(values)
    _start_boxes(values, tmp_path, capsys)
    assert len(probes.from_scratch_refined_detect_run(values)) == 64

    # The person's part. Until every frame is decided nothing is accepted.
    session = _open_review(values, monkeypatch)
    positions = _review_every_frame(session, values)
    backend.apply_detection_collection(session, position=positions["plain"], detections=[])
    assert _accept(values) == 1
    assert "unresolved frames include [5]" in capsys.readouterr().out
    with pytest.raises(probes.ProbeNotSatisfied, match="must be approved"):
        probes.from_scratch_detection_review_approved(values)
    backend.apply_detection_collection(session, position=positions["plain"], detections=[
        {"bbox_norm": [0.25, 0.75, 0.125, 0.125]}])
    assert backend.detect_frame_review_completion_guard(session)["ready"] is True
    assert _accept(values) == 0
    capsys.readouterr()

    # The gate holds, and the box run is still the from-scratch run.
    gate = probes.from_scratch_detection_review_approved(values)
    assert len(gate) == 64
    assert len(probes.from_scratch_refined_detect_run(values)) == 64
    table = _instances(values)
    frames = np.asarray(table["frame_indices"][:]).tolist()
    assert frames == [0, 1, 1, 3, 4, 5]
    first, second = _keys_on_frame(values, 1)
    assert first > second  # stored by row id; the keys are the other way round

    # publish_crops: absent, then cut from the store's frames at the sealed size.
    with pytest.raises(probes.ProbeNotSatisfied, match="crop run is absent"):
        probes.full_frame_training_store_crop_run({**values, probes.GATE_EVIDENCE_KEY: gate})
    published = _publish_crops(values, tmp_path, capsys)
    assert published["materialization_provider"] == "sampled_training_images_full"
    assert published["detect_run"] is None
    evidence = probes.full_frame_training_store_crop_run({**values, probes.GATE_EVIDENCE_KEY: gate})
    assert len(evidence) == 64

    root = zarr.open_group(str(store), mode="r", use_consolidated=False)
    crops = root[f"crop_runs/{values['crop_run']}"]
    # One crop per reviewed box: two for the frame with two, none for the negative frame.
    assert crops["roi_images"].shape == (6, CROP, CROP)
    assert np.asarray(crops["frame_indices"][:]).tolist() == frames
    assert np.asarray(crops["instance_key"][:]).tolist() == np.asarray(table["instance_key"][:]).tolist()
    assert np.asarray(crops["source_frame_indices"][:]).tolist() == [source_frames[f] for f in frames]
    assert crops.attrs["summary_statistics"]["negative_frames"] == 1
    # Each crop is the CROP x CROP window centred on its box, zero outside the frame.
    corners = np.asarray(crops["roi_coordinates_full"][:])
    boxes = np.asarray(crops["bbox_norm_coords"][:], dtype=np.float64)
    for row, frame in enumerate(frames):
        x = int(np.rint(boxes[row, 0] * WIDTH)) - CROP // 2
        y = int(np.rint(boxes[row, 1] * HEIGHT)) - CROP // 2
        assert corners[row].tolist() == [x, y]
        padded = np.zeros((HEIGHT + 2 * CROP, WIDTH + 2 * CROP), dtype=np.uint8)
        padded[CROP:CROP + HEIGHT, CROP:CROP + WIDTH] = _frame_pixels(source_frames[frame])
        assert np.array_equal(crops["roi_images"][row], padded[y + CROP:y + 2 * CROP, x + CROP:x + 2 * CROP])
    # The corner box: its crop starts outside the frame and is zero there.
    corner = frames.index(positions["corner"])
    assert corners[corner].tolist() == [4 - CROP // 2, 3 - CROP // 2]
    assert not np.asarray(crops["roi_images"][corner])[:CROP // 2 - 3, :].any()
    assert crops.attrs["summary_statistics"]["padded_rows"] == 1
    # The large box: the crop is still CROP x CROP, and the box reaches past it.
    large = frames.index(positions["large"])
    assert np.asarray(crops["bbox_roi_xyxy"][large]).tolist() == [-32.0, -20.0, 64.0, 52.0]
    # The crop run declares what an images_full crop run declares today, and no pixel format name.
    assert crops.attrs["training_materialization_provider"] == "sampled_training_images_full"
    assert crops.attrs["source_images_path"] == "raw_video/images_full"
    assert crops.attrs["source_pixels"] == "sampled_embedded_full_frame_uint8"
    assert crops.attrs["padding_mode"] == "zero_outside_source_frame"
    assert crops.attrs["source_refined_detect_run"] == values["refined_run"]
    assert not [name for name in crops.attrs if "pixel_contract" in name or "compress" in name]

    # The store's composition record says the boxes had no detector run behind them.
    payload = root.attrs["training_dataset_composition"]["payload"]
    assert payload["schema_version"] == 2
    detection = payload["review_surfaces"]["detection"]
    assert (detection["detect_run"], detection["detect_row_count"]) == (None, None)
    assert detection["refined_row_count"] == 6
    assert detection["box_start"] == {
        "kind": FROM_SCRATCH_START_KIND,
        "record": f"refined_detect_runs/{values['refined_run']}@{FROM_SCRATCH_START_ATTR}",
        "record_sha256": composition.canonical_json_sha256(from_scratch_start_record(
            reason=REASON, frame_count=6)),
    }
    # One store with no detector run in it, where the task says each step publishes.
    assert "detect_runs" not in root
    for key in ("refined_run_path", "crop_run_path"):
        assert (Path(values[key]) / "zarr.json").is_file()
    assert sorted(path.name for path in store.parent.glob("*_training.zarr")) == [store.name]
    assert not no_registry.exists()

    # A review that moves after the gate accepted it is not the review the crops were cut from.
    with pytest.raises(probes.ProbeNotSatisfied, match="review changed after the gate accepted it"):
        probes.full_frame_training_store_crop_run({**values, probes.GATE_EVIDENCE_KEY: "0" * 64})
    with pytest.raises(probes.ProbeNotSatisfied, match="not the sealed 64 x 64"):
        probes.full_frame_training_store_crop_run(
            {**values, "crop_roi_size": "64", probes.GATE_EVIDENCE_KEY: gate})


# --- the gate ----------------------------------------------------------------------------


def _reviewed_from_scratch_store(tmp_path: Path, monkeypatch, capsys) -> dict[str, str]:
    values = _store_with_base(tmp_path, monkeypatch)
    _start_boxes(values, tmp_path, capsys)
    session = _open_review(values, monkeypatch)
    _review_every_frame(session, values)
    assert _accept(values) == 0
    capsys.readouterr()
    return values


def test_the_gate_takes_a_from_scratch_run_only_when_it_is_named_without_a_detector_run(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    values = _reviewed_from_scratch_store(tmp_path, monkeypatch, capsys)
    store = values["training_zarr"]

    base = composition.validate_training_detection_review_base(
        store, refined_run_id=values["refined_run"])
    assert (base.detect_run_id, base.detect_row_count) == (None, None)
    assert base.from_scratch_start_sha256 is not None and base.refined_row_count == 6

    # A detector run named for it is a contradiction, not something to ignore.
    with pytest.raises(composition.TrainingDatasetCompositionError,
                       match="was drawn from scratch; it has no detector run"):
        composition.validate_training_detection_review_base(
            store, detect_run_id="detect_x", refined_run_id=values["refined_run"])
    # A run found by selector is never a from-scratch run: the full rule applies.
    with pytest.raises(composition.TrainingDatasetCompositionError,
                       match="must contain detect_runs and refined_detect_runs"):
        composition.validate_training_detection_review_base(store)


def _add_a_detector_row(group: zarr.Group) -> None:
    table = group["instances"]
    rows = np.asarray(table["source_detect_row_index"][:])
    rows[0] = 0
    table["source_detect_row_index"][:] = rows


def _relabel_a_box_as_a_detector_box(group: zarr.Group) -> None:
    table = group["instances"]
    kinds = np.asarray(table["source_kind_codes"][:])
    kinds[0] = 1
    table["source_kind_codes"][:] = kinds


def _name_a_detector_run(group: zarr.Group) -> None:
    group.attrs["source_detect_run"] = "detect_x"


def _start_on_other_frames(group: zarr.Group) -> None:
    group.attrs[FROM_SCRATCH_START_ATTR] = {**group.attrs[FROM_SCRATCH_START_ATTR], "frame_count": 7}


def _drop_the_reason(group: zarr.Group) -> None:
    group.attrs[FROM_SCRATCH_START_ATTR] = {**group.attrs[FROM_SCRATCH_START_ATTR], "reason": ""}


def _make_it_selectable(group: zarr.Group) -> None:
    group.attrs["stage_selector_eligible"] = True


@pytest.mark.parametrize("change,reason", [
    (_add_a_detector_row, "1 of its 6 boxes were not drawn by a person"),
    (_relabel_a_box_as_a_detector_box, "1 of its 6 boxes were not drawn by a person"),
    (_name_a_detector_run, "also names a detector run"),
    (_start_on_other_frames, "was started on 7 frames, but the store holds 6"),
    (_drop_the_reason, "is not a palette.refined_detect_from_scratch_start version 1 record"),
    (_make_it_selectable, "is not a selector-ineligible candidate"),
])
def test_a_run_that_contradicts_its_from_scratch_record_does_not_pass_the_gate(
    tmp_path: Path, monkeypatch, capsys, change, reason: str
) -> None:
    values = _reviewed_from_scratch_store(tmp_path, monkeypatch, capsys)
    assert len(probes.from_scratch_detection_review_approved(values)) == 64

    change(zarr.open_group(values["refined_run_path"], mode="r+", use_consolidated=False))

    with pytest.raises(probes.ProbeNotSatisfied, match=reason):
        probes.from_scratch_detection_review_approved(values)
    # The crop step refuses it for the same reason before it copies anything.
    with pytest.raises(composition.TrainingDatasetCompositionError, match=reason):
        crop_cli.main([values["training_zarr"], "--sampled-images-full", "--roi-size", str(CROP),
                       "--refined-detect-run", values["refined_run"],
                       "--run-id", values["crop_run"], "--scratch-root", str(_scratch(tmp_path))])
    assert not Path(values["crop_run_path"]).exists()


def test_a_from_scratch_run_takes_crops_only_from_the_stores_full_frames_into_the_store(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    values = _reviewed_from_scratch_store(tmp_path, monkeypatch, capsys)
    common = ["--refined-detect-run", values["refined_run"], "--run-id", values["crop_run"],
              "--scratch-root", str(_scratch(tmp_path))]

    # Not from a crop video: nothing has shown those crops against a from-scratch run.
    def never_cut(*_args, **_kwargs):
        raise AssertionError("a refused provider reached its crop writer")

    with pytest.raises(ValueError, match="was drawn from scratch. Its crops are cut from the "
                                         "store's own full frames"):
        crop_publication._add_reviewed_crops_to_training_store(
            training_zarr=values["training_zarr"], run_id=values["crop_run"],
            refined_run_id=values["refined_run"], scratch_root=_scratch(tmp_path),
            copy_backend="python", materialization_provider="sampled_acquisition_crop_video_hybrid",
            materialize=never_cut, publication_inputs={})
    # Not as a second store: a recording has one training store.
    with pytest.raises(ValueError, match="was drawn from scratch"):
        crop_cli.main([str(tmp_path / "copy_training.zarr"), "--create-artifact",
                       "--base-training-zarr", values["training_zarr"],
                       "--sampled-images-full", "--roi-size", str(CROP), *common])
    assert not Path(values["crop_run_path"]).exists()
    assert not (tmp_path / "copy_training.zarr").exists()


def test_a_from_scratch_run_accepted_some_other_way_does_not_pass_the_gate(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    values = _reviewed_from_scratch_store(tmp_path, monkeypatch, capsys)
    group = zarr.open_group(values["refined_run_path"], mode="r+", use_consolidated=False)
    status = dict(group.attrs["detect_review_status"])
    status.pop("authority_scope")
    group.attrs["detect_review_status"] = status
    with pytest.raises(probes.ProbeNotSatisfied, match="must be accepted as a selector-ineligible"):
        probes.from_scratch_detection_review_approved(values)


def test_a_run_made_from_a_detector_run_cannot_pass_as_a_from_scratch_run(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """The from-scratch record does not take a detector-run store past its detector run."""

    store, spec_path = crop_stream_chain._store_with_detector_run(tmp_path, monkeypatch)
    crop_stream_chain._seed_review(store)
    crop_stream_chain._review_and_accept(store, monkeypatch)
    capsys.readouterr()
    values = crop_stream_chain._values(store, spec_path)
    assert len(probes.detection_review_approved(values)) == 64
    mine = {"training_zarr": str(store), "refined_run": crop_stream_chain.REFINED_RUN}

    # As it is, this chain's gate does not take it: it is not a from-scratch run.
    with pytest.raises(probes.ProbeNotSatisfied, match="is not a from-scratch start"):
        probes.from_scratch_detection_review_approved(mine)

    # With a from-scratch record written onto it, the record does not hold.
    group = zarr.open_group(
        str(store / "refined_detect_runs" / crop_stream_chain.REFINED_RUN),
        mode="r+", use_consolidated=False)
    frames = int(zarr.open_group(str(store), mode="r", use_consolidated=False)[
        "raw_video/images_full"].shape[0])
    group.attrs[FROM_SCRATCH_START_ATTR] = from_scratch_start_record(reason=REASON, frame_count=frames)
    with pytest.raises(probes.ProbeNotSatisfied, match="also names a detector run"):
        probes.from_scratch_detection_review_approved(mine)
    with pytest.raises(FromScratchStartError, match="also names a detector run"):
        require_from_scratch_start(group, frame_count=frames)
    del group.attrs["source_detect_run"]
    del group.attrs["source_detect_path"]
    with pytest.raises(FromScratchStartError, match="detector rows"):
        require_from_scratch_start(group, frame_count=frames)
    # The other chain's gate refuses the relabelled run too.
    with pytest.raises(probes.ProbeNotSatisfied, match="does not hold as a from-scratch start"):
        probes.detection_review_approved(values)


def test_a_store_with_a_detector_run_is_held_to_its_detector_run_as_before(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    store, spec_path = crop_stream_chain._store_with_detector_run(tmp_path, monkeypatch)
    crop_stream_chain._seed_review(store)
    crop_stream_chain._review_and_accept(store, monkeypatch)
    capsys.readouterr()

    base = composition.validate_training_detection_review_base(
        store, detect_run_id=crop_stream_chain.DETECT_RUN, refined_run_id=crop_stream_chain.REFINED_RUN)
    assert base.detect_run_id == crop_stream_chain.DETECT_RUN and base.from_scratch_start_sha256 is None
    assert isinstance(base.detect_row_count, int)

    # Without its detector run the store does not pass, named or not.
    shutil.rmtree(store / "detect_runs")
    for arguments in (dict(refined_run_id=crop_stream_chain.REFINED_RUN),
                      dict(detect_run_id=crop_stream_chain.DETECT_RUN,
                           refined_run_id=crop_stream_chain.REFINED_RUN)):
        with pytest.raises(composition.TrainingDatasetCompositionError,
                           match="must contain detect_runs and refined_detect_runs"):
            composition.validate_training_detection_review_base(store, **arguments)


# --- the approval is bound to the boxes, as on the detector route ------------------------
#
# accept_detect_review writes a box binding beside the status of every run it
# approves (fisheye.shared.detect_review_box_binding). A from-scratch run is
# always accepted through it, so it always carries one, and the gate compares
# the run's boxes with it on this route as it does for a detector-run store.


def _run_group(values: dict[str, str], mode: str = "r") -> zarr.Group:
    return zarr.open_group(values["refined_run_path"], mode=mode, use_consolidated=False)


def _move_a_box(values: dict[str, str], row: int = 1) -> None:
    boxes = _run_group(values, "r+")["instances/bbox_norm_coords"]
    moved = np.asarray(boxes[row])
    moved[0] += 0.01
    boxes[row] = moved


def test_accepting_a_from_scratch_run_binds_its_boxes_beside_the_status(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    values = _store_with_base(tmp_path, monkeypatch)
    _start_boxes(values, tmp_path, capsys)
    session = _open_review(values, monkeypatch)
    _review_every_frame(session, values)
    # Drawing boxes binds nothing; the acceptance does.
    assert BOX_BINDING_ATTR not in _run_group(values).attrs

    assert _accept(values) == 0
    capsys.readouterr()

    run = _run_group(values)
    status = dict(run.attrs["detect_review_status"])
    binding = dict(run.attrs[BOX_BINDING_ATTR])
    receipt = status["selector_ineligible_candidate_receipt"]
    frames = np.asarray(run["instances/frame_indices"][:])
    boxes = np.asarray(run["instances/bbox_norm_coords"][:])
    assert (binding["schema_id"], binding["bound_by"]) == (BOX_BINDING_SCHEMA_ID, BOUND_BY_ACCEPTANCE)
    assert binding["source_refined_detect_run"] == values["refined_run"] and "evidence" not in binding
    # The rows as stored, in stored order: by frame and row id, not by key.
    assert binding["boxes"] == written_boxes_record(frames, boxes)
    assert binding["boxes"]["row_count"] == 6 and binding["row_sha256_16"] == row_digests(frames, boxes)
    # The review it belongs to.
    assert binding["review_status_sha256"] == composition.canonical_json_sha256(status)
    assert binding["candidate_receipt_sha256"] == composition.canonical_json_sha256(dict(receipt))
    assert binding["frame_decision_digest"] == receipt["frame_decision_digest"]
    # Beside the status and beside the from-scratch record, in neither. The
    # status says only that the approval was made with a binding.
    assert not {"boxes", "box_binding", BOX_BINDING_ATTR} & set(status)
    assert status[BOX_BINDING_STATUS_KEY] == BOX_BINDING_SCHEMA_VERSION == binding["schema_version"]
    assert run.attrs[FROM_SCRATCH_START_ATTR] == from_scratch_start_record(reason=REASON, frame_count=6)
    assert len(probes.from_scratch_detection_review_approved(values)) == 64
    assert len(probes.from_scratch_refined_detect_run(values)) == 64


def test_a_box_of_a_from_scratch_run_moved_after_acceptance_is_refused_by_the_gate(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    values = _reviewed_from_scratch_store(tmp_path, monkeypatch, capsys)
    gate = probes.from_scratch_detection_review_approved(values)
    _publish_crops(values, tmp_path, capsys)
    assert probes.full_frame_training_store_crop_run({**values, probes.GATE_EVIDENCE_KEY: gate})

    _move_a_box(values)

    run_path = f"refined_detect_runs/{values['refined_run']}"
    refused = (f"{run_path}: its boxes are not the boxes bound to its approval: "
               "1 of 6 rows differ, starting with rows \\[1\\]")
    with pytest.raises(composition.TrainingDatasetCompositionError, match=refused):
        composition.validate_training_detection_review_base(
            values["training_zarr"], refined_run_id=values["refined_run"])
    with pytest.raises(probes.ProbeNotSatisfied, match=refused):
        probes.from_scratch_detection_review_approved(values)
    with pytest.raises(probes.ProbeNotSatisfied, match=refused):
        probes.full_frame_training_store_crop_run({**values, probes.GATE_EVIDENCE_KEY: gate})
    # The moved box is still a drawn box: only the binding refuses it.
    assert len(probes.from_scratch_refined_detect_run(values)) == 64
    # The crop step refuses too, before it copies anything.
    with pytest.raises(composition.TrainingDatasetCompositionError, match=refused):
        crop_cli.main([values["training_zarr"], "--sampled-images-full", "--roi-size", str(CROP),
                       "--refined-detect-run", values["refined_run"],
                       "--run-id", "crop_dan_v2", "--scratch-root", str(_scratch(tmp_path))])
    assert not (Path(values["training_zarr"]) / "crop_runs" / "crop_dan_v2").exists()


def test_a_from_scratch_binding_does_not_outlive_the_review_it_was_made_for(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    values = _reviewed_from_scratch_store(tmp_path, monkeypatch, capsys)
    group = _run_group(values, "r+")
    status = dict(group.attrs["detect_review_status"])

    # Approved again by writing the status, without accept_detect_review.
    group.attrs["detect_review_status"] = {**status, "notes": "second approval"}
    with pytest.raises(probes.ProbeNotSatisfied, match="box binding was made for another review"):
        probes.from_scratch_detection_review_approved(values)
    # Accepted again with the command: bound again, and the gate holds.
    assert _accept(values) == 0
    capsys.readouterr()
    assert len(probes.from_scratch_detection_review_approved(values)) == 64


def test_a_from_scratch_run_whose_binding_was_removed_is_refused_by_the_gate(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """The status says the approval was made with a binding, so a missing one was removed.

    ``accept_detect_review`` writes ``box_binding_schema_version`` into the
    status of every approval it binds. Every from-scratch run is accepted
    through it, so a from-scratch run without its binding is refused
    everywhere the binding is read.
    """

    values = _reviewed_from_scratch_store(tmp_path, monkeypatch, capsys)
    gate = probes.from_scratch_detection_review_approved(values)
    _publish_crops(values, tmp_path, capsys)
    assert _run_group(values).attrs["detect_review_status"][
        BOX_BINDING_STATUS_KEY] == BOX_BINDING_SCHEMA_VERSION

    del _run_group(values, "r+").attrs[BOX_BINDING_ATTR]

    run_path = f"refined_detect_runs/{values['refined_run']}"
    refused = (f"{run_path}: its review status records that the approval was made with a box "
               "binding \\(box_binding_schema_version\\), and the run carries none")
    with pytest.raises(composition.TrainingDatasetCompositionError, match=refused):
        composition.validate_training_detection_review_base(
            values["training_zarr"], refined_run_id=values["refined_run"])
    with pytest.raises(probes.ProbeNotSatisfied, match=refused):
        probes.from_scratch_detection_review_approved(values)
    with pytest.raises(probes.ProbeNotSatisfied, match=refused):
        probes.full_frame_training_store_crop_run({**values, probes.GATE_EVIDENCE_KEY: gate})
    # The crop step refuses too, before it copies anything.
    with pytest.raises(composition.TrainingDatasetCompositionError, match=refused):
        crop_cli.main([values["training_zarr"], "--sampled-images-full", "--roi-size", str(CROP),
                       "--refined-detect-run", values["refined_run"],
                       "--run-id", "crop_dan_v2", "--scratch-root", str(_scratch(tmp_path))])
    assert not (Path(values["training_zarr"]) / "crop_runs" / "crop_dan_v2").exists()
    # And the detection export's named-run admission, naming the run once.
    root = zarr.open_group(values["training_zarr"], mode="r", use_consolidated=False)
    with pytest.raises(NamedRefinedRunError, match="and the run carries none") as named:
        admit_named_refined_detect_run(
            root, values["refined_run"], archive_path=values["training_zarr"])
    assert str(named.value).count(run_path) == 1

    # Accepted again with the command: bound again, and the gate holds.
    assert _accept(values) == 0
    capsys.readouterr()
    assert len(probes.from_scratch_detection_review_approved(values)) == 64


def test_a_from_scratch_run_names_no_review_basis_and_the_gate_checks_one_if_named(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    values = _reviewed_from_scratch_store(tmp_path, monkeypatch, capsys)
    store = values["training_zarr"]
    root = zarr.open_group(store, mode="r", use_consolidated=False)
    run = root[f"refined_detect_runs/{values['refined_run']}"]

    # Accepted after a review session: no basis, so nothing to check again.
    assert "review_basis" not in run.attrs["detect_review_status"]
    assert recheck_accepted_review_basis(root, run) is None
    # It cannot be accepted on a basis: it carries no record of a basis's tool.
    assert accept_detect_review.main([
        store, "--refined-run", values["refined_run"], "--strict", "--state", "approved",
        "--intended-use", "training", "--reviewer", "tester", "--method", "manual",
        "--selector-ineligible-candidate", "--review-basis", "recovered_historical_review",
        "--notes", "tester, 2026-12-25: on the earlier review", "--json",
    ]) == 1
    assert "carries no palette.refined_detect_recovered_boxes record" in capsys.readouterr().out
    assert len(probes.from_scratch_detection_review_approved(values)) == 64

    # A status given a basis by hand, with the binding redone for that status
    # so that only the basis is left to refuse it: the gate checks the basis
    # on this route too.
    group = _run_group(values, "r+")
    group.attrs["detect_review_status"] = {
        **dict(group.attrs["detect_review_status"]), "review_basis": "recovered_historical_review"}
    write_box_binding_at_acceptance(group, values["refined_run"])
    with pytest.raises(probes.ProbeNotSatisfied, match="its review basis no longer holds"):
        probes.from_scratch_detection_review_approved(values)


# --- accepting again on a from-scratch store that already has crops ----------------------


def test_accepting_again_on_a_from_scratch_store_that_has_crops_leaves_the_root_file_alone(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    values = _store_with_base(tmp_path, monkeypatch)
    store = Path(values["training_zarr"])
    _start_boxes(values, tmp_path, capsys)
    session = _open_review(values, monkeypatch)
    _review_every_frame(session, values)
    # The first acceptance marks the store, before any crops exist.
    before = (store / "zarr.json").read_bytes()
    assert _accept(values) == 0
    capsys.readouterr()
    assert (store / "zarr.json").read_bytes() != before
    assert zarr.open_group(str(store), mode="r", use_consolidated=False).attrs[
        "training_artifact_status"] == "review_complete"
    gate = probes.from_scratch_detection_review_approved(values)
    _publish_crops(values, tmp_path, capsys)
    root_file = (store / "zarr.json").read_bytes()
    binding = dict(bind_training_crop_materialization(store, run_id=values["crop_run"]).binding)
    assert json.loads(root_file)["consolidated_metadata"]

    # The review is accepted again, as it is after a reopened review.
    assert _accept(values) == 0
    capsys.readouterr()

    # The root file, with its consolidated metadata, is byte for byte what it
    # was, and the crop run, which was not touched, still binds.
    assert (store / "zarr.json").read_bytes() == root_file
    assert dict(bind_training_crop_materialization(
        store, run_id=values["crop_run"]).binding) == binding
    # The crops were cut for the earlier approval, and the crop check says so
    # instead of failing on missing consolidated metadata.
    again = probes.from_scratch_detection_review_approved(values)
    assert again != gate
    with pytest.raises(probes.ProbeNotSatisfied, match="composition receipt is absent or stale"):
        probes.full_frame_training_store_crop_run({**values, probes.GATE_EVIDENCE_KEY: again})


# --- the detection export's named-run admission ------------------------------------------


def test_the_detection_export_takes_a_named_from_scratch_run_and_holds_it_to_its_boxes(
    tmp_path: Path, monkeypatch, no_registry: Path, capsys
) -> None:
    """What ``prepare_detect_training --refined-run`` and the merged export do with a from-scratch run.

    The named-run admission (``fisheye.shared.zarr.detect_training_box_source``)
    was not changed for this route. It calls the crop gate's validator with
    the detector run the box run names, which for a from-scratch run is none:
    so the run is taken by the from-scratch rule and held to its box binding.
    """

    values = _reviewed_from_scratch_store(tmp_path, monkeypatch, capsys)
    store = Path(values["training_zarr"])
    name = values["refined_run"]
    run_path = f"refined_detect_runs/{name}"

    def admit() -> dict:
        root = zarr.open_group(str(store), mode="r", use_consolidated=False)
        return admit_named_refined_detect_run(root, name, archive_path=store)

    record = admit()
    assert record["refined_run"] == name and record["selector_eligible"] is False
    assert record["review"]["method"] == "manual" and "review_basis" not in record["review"]
    assert record["boxes_bound_to_approval"] == BOXES_COMPARED_WITH_ACCEPTANCE
    assert record["box_binding"]["bound_by"] == BOUND_BY_ACCEPTANCE
    assert record["boxes"]["row_count"] == 6
    assert (record["frame_decision"]["positive_frame_count"],
            record["frame_decision"]["negative_frame_count"]) == (5, 1)
    # Not a rule, a gap: the record names no detector run, and nothing in it
    # says the boxes were drawn from scratch. (A crop run's composition
    # record does, as box_start.)
    assert "source_detect_run" not in record and "box_rule" not in record

    # The real preflight and the real merged export.
    manifest_path = named_run_fixtures._prepare(tmp_path, [store], "--refined-run", name)
    assert json.loads(manifest_path.read_text())["datasets"][0]["box_source"] == record
    merged = named_run_fixtures._export(tmp_path, manifest_path)
    capsys.readouterr()
    export_record = merged.attrs["training_export"]
    assert export_record["box_sources"]["sources"][0]["refined_run"] == name
    assert (export_record["positive_frame_count"], export_record["negative_frame_count"]) == (5, 1)
    # The set's rows are the run's rows in stored order (by frame, then row
    # id; not key order), with its boxes as float32.
    labels = merged[export_record["canonical_label_path"]]
    table = _instances(values)
    assert np.asarray(labels["frame_indices"][:]).tolist() == [0, 1, 1, 3, 4, 5]
    assert np.asarray(labels["instance_key"][:]).tolist() == np.asarray(table["instance_key"][:]).tolist()
    assert np.array_equal(
        np.asarray(labels["bbox_norm_coords"][:], dtype=np.float32),
        np.asarray(table["bbox_norm_coords"][:], dtype=np.float32),
    )
    assert not no_registry.exists()

    # A box moved after the approval: refused by the admission, the preflight
    # and the export's re-admission, naming the run once.
    _move_a_box(values)
    with pytest.raises(NamedRefinedRunError, match="1 of 6 rows differ") as refused:
        admit()
    assert str(refused.value).startswith(f"{run_path}: its approval does not hold")
    assert str(refused.value).count(run_path) == 1
    with pytest.raises(ValueError, match="1 of 6 rows differ"):
        named_run_fixtures._prepare(tmp_path, [store], "--refined-run", name, out="moved")
    assert not (tmp_path / "moved").exists()
    with pytest.raises(NamedRefinedRunError, match="1 of 6 rows differ"):
        named_run_fixtures._export(tmp_path, manifest_path, out="export_moved")
    assert not (tmp_path / "export_moved").exists()
