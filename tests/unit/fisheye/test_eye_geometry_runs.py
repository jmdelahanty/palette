"""Producer tests for ``analysis/eye_geometry_runs`` (recipe C).

Most tests use a small real Zarr source archive with the contract fixture's
upstream stubs (raw run with a recorded pixel digest, refined run with a core
``run_manifest``) plus dense refined eye masks, and synthetic translation
offsets handed to the producer as a ``ResolvedEyeGeometrySource``.  The real
resolver is exercised end to end through a bundle-published archive in
``test_bundle_published_refined_run_end_to_end``.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr

import fisheye.analysis.eye_geometry_runs as producer
import fisheye.shared.eye_geometry_run_contract as contract
from fisheye.shared.eye_geometry_pixel_provider import (
    EyeGeometryPixelProviderError,
    InMemoryEyeGeometryPixelProvider,
)
from fisheye.shared.eye_geometry_run_contract import (
    EYE_GEOMETRY_ARRAY_PATHS,
    EYE_GEOMETRY_COMPONENT_ORDER,
    UNVERIFIED_MASK_RUN_HAS_NO_PIXEL_DIGEST,
    build_refined_source_binding,
    eye_geometry_run_path,
    eye_geometry_write_row_block,
    validate_eye_geometry_run,
)
from fisheye.shared.detect_reason_codec import decode_reason_bytes
from fisheye.shared.mask_geometry import (
    DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_ID,
    DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1,
    DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V2,
    DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V2_ID,
    STORED_POINT_CONVENTION_CONTINUOUS_PIXEL_EDGE,
    STORED_POINT_CONVENTION_KEY,
    measure_mask_ellipse_darkness_weighted,
    raster_index_points_to_pixel_edge,
)
from fisheye.shared.mask_store import MaskStore, open_mask_store
from fisheye.shared.roi_pixel_contract import ORANGE_MONO_PYNVVC_LUMA_CONTRACT_NAME
from fisheye.shared.subject_shape_coordinate_publication import project_subject_shape_ellipses
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from tests.unit.fisheye.eye_geometry_run_fixture import (
    FIXTURE_RAW_RUN,
    FIXTURE_REFINED_RUN,
    _write_upstream,
    write_fixture_pixel_crop,
)

RECIPE_ID = DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_ID
BUNDLE = "subject_mask_bundle_fixture"  # resolution is patched in the plan/CLI tests
RUN_NAME = "eye_geometry_2026-12-21_12-00-00"
LABELS = ("subject_body", "eye_left", "eye_right", "swim_bladder")
ROI = 24
RAW_PATH = f"subject_mask_runs/{FIXTURE_RAW_RUN}"
# The fixture's signed pixel crop run reference (deterministic for its name).
CROP_REFERENCE = write_fixture_pixel_crop(zarr.open_group(store={}, mode="w"), np.zeros(1, np.uint64))
# Rows built to reach each failure reason the producer can store.
SPECIAL_ROWS = {
    1: ("eye_left", "empty_mask"),
    2: ("eye_right", "ellipse_insufficient_foreground_support"),
    3: ("both", "pixels_unavailable"),
    4: ("eye_left", "mask_touches_out_of_frame_padding"),
    5: ("both", "insufficient_weighted_support"),
    6: ("eye_left", "reference_region_insufficient"),
    7: ("eye_left", "ellipse_invalid_params"),
}


def _disk(cy: float, cx: float, ry: float, rx: float) -> np.ndarray:
    yy, xx = np.mgrid[:ROI, :ROI]
    return (((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2) <= 1.0


def _synthetic_rows(rows: int, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    pixels = np.empty((rows, ROI, ROI), dtype=np.uint8)
    masks = np.zeros((rows, len(LABELS), ROI, ROI), dtype=np.uint8)
    in_frame = np.ones((rows, ROI, ROI), dtype=bool)
    available = np.ones(rows, dtype=bool)
    for row in range(rows):
        jitter = (row % 5) * 0.3
        left = _disk(8 + jitter, 7, 3.2, 2.4)
        right = _disk(8, 16 - jitter, 2.6, 3.4)
        image = rng.normal(170, 6, size=(ROI, ROI))
        image[_disk(8 + jitter, 7, 2.6, 1.9)] -= 90
        image[_disk(8, 16 - jitter, 2.0, 2.8)] -= 80
        masks[row, 0, 4:22, 5:19] = 1
        masks[row, 1] = left
        masks[row, 2] = right
        if row == 1:
            masks[row, 1] = 0
        elif row == 2:
            masks[row, 2] = 0
            masks[row, 2, 8, 14:19] = 1
        elif row == 3:
            available[row] = False
        elif row == 4:
            masks[row, 1] = _disk(8, 4, 3.0, 2.0)
            in_frame[row, :, :3] = False
            image[:, :3] = 0
        elif row == 5:
            image[:] = 128
        elif row == 6:
            masks[row, 2] = 1
        elif row == 7:
            masks[row, 1] = 0
            masks[row, 1, 9, 2:22] = 1
            image[9, 2:22] -= 60
        pixels[row] = np.clip(image, 0, 255).astype(np.uint8)
        if not available[row]:
            pixels[row] = 0
    offsets = np.stack(
        [100.0 + 0.5 * np.arange(rows), 200.0 + 2.0 * np.arange(rows)], axis=1
    ).astype(np.float64)
    return {
        "pixels": pixels,
        "masks": masks,
        "in_frame": in_frame,
        "available": available,
        "offsets": offsets,
    }


def _pixels_sha256(pixels: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(pixels).tobytes()).hexdigest()


def _write_source(path: Path, data: dict[str, np.ndarray], *, record_pixel_digest: bool = True) -> None:
    root = zarr.open_group(str(path), mode="w")
    rows = int(data["pixels"].shape[0])
    _write_upstream(
        root,
        row_count=rows,
        pixels_sha256=_pixels_sha256(data["pixels"]),
        record_pixel_digest=record_pixel_digest,
    )
    refined = root[f"refined_subject_masks_runs/{FIXTURE_REFINED_RUN}"]
    refined.attrs["mask_labels"] = list(LABELS)
    refined.create_array(
        "masks_roi",
        data=data["masks"],
        chunks=(min(rows, 64), 1, ROI, ROI),
    )


def _resolved(path: Path, data: dict[str, np.ndarray]) -> producer.ResolvedEyeGeometrySource:
    root = zarr.open_group(str(path), mode="r", use_consolidated=False)
    refined_path = f"refined_subject_masks_runs/{FIXTURE_REFINED_RUN}"
    store = open_mask_store(root[refined_path], source_path=refined_path, prefer="dense")
    return producer.ResolvedEyeGeometrySource(
        source_root=root,
        source_zarr_path=path.resolve(),
        refined_run_name=FIXTURE_REFINED_RUN,
        subject_mask_bundle_id=None,
        row_count=int(store.n_rows),
        roi_shape_hw=store.shape_hw,
        mask_encoding=store.encoding,
        eye_channel_indices=(store.component_index("eye_left"), store.component_index("eye_right")),
        source_camera_offsets_xy=data["offsets"],
        refined_binding=build_refined_source_binding(root, FIXTURE_REFINED_RUN),
    )


def _provider(
    data: dict[str, np.ndarray],
    *,
    recorded: str | None | bool = True,
    pixels: np.ndarray | None = None,
    ranges: list[tuple[int, int]] | None = None,
    **kwargs: Any,
) -> InMemoryEyeGeometryPixelProvider:
    rows = int(data["pixels"].shape[0])
    digest = _pixels_sha256(data["pixels"]) if recorded is True else recorded
    comparisons = [
        {
            "row_start": start,
            "row_stop": stop,
            "mask_run_path": RAW_PATH,
            "mask_run_recorded_pixels_sha256": digest,
        }
        for start, stop in (ranges or [(0, rows)])
    ]
    return InMemoryEyeGeometryPixelProvider(
        pixels=data["pixels"] if pixels is None else pixels,
        in_frame=data["in_frame"],
        available=data["available"],
        comparisons=comparisons,
        pixel_contract_name=ORANGE_MONO_PYNVVC_LUMA_CONTRACT_NAME,
        crop_run_reference=CROP_REFERENCE,
        unverified_reason=None if digest is not None else UNVERIFIED_MASK_RUN_HAS_NO_PIXEL_DIGEST,
        **kwargs,
    )


def _produce(
    tmp_path: Path,
    data: dict[str, np.ndarray],
    *,
    output_name: str = "out.zarr",
    record_pixel_digest: bool = True,
    source_name: str = "source.zarr",
    provider: Any = None,
    **kwargs: Any,
) -> tuple[zarr.Group, zarr.Group, dict[str, Any]]:
    # The in-memory provider is a custom provider handed over as a callable.
    kwargs.setdefault("pixel_provider_record", contract.build_pixel_provider_record("custom", "python_callable_not_named"))
    source_path = tmp_path / source_name
    if not source_path.exists():
        _write_source(source_path, data, record_pixel_digest=record_pixel_digest)
    output_path = tmp_path / output_name
    output_root = zarr.open_group(str(output_path), mode="a", use_consolidated=False)
    source = _resolved(source_path, data)
    summary = producer.write_eye_geometry_run(
        source,
        output_root=output_root,
        pixel_provider=provider
        or _provider(data, recorded=True if record_pixel_digest else None),
        recipe_id=kwargs.pop("recipe_id", RECIPE_ID),
        run_name=kwargs.pop("run_name", RUN_NAME),
        command="pytest eye geometry producer",
        output_zarr_path=output_path,
        **kwargs,
    )
    return source.source_root, output_root, summary


def _arrays(output_root: zarr.Group, run_name: str = RUN_NAME) -> dict[str, np.ndarray]:
    run = output_root[eye_geometry_run_path(run_name)]
    return {path: np.asarray(run[path][...]) for path in EYE_GEOMETRY_ARRAY_PATHS}


def _expected(data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Call the calculation directly, row by row and eye by eye."""

    rows = int(data["pixels"].shape[0])
    out: dict[str, np.ndarray] = {}
    for index, component in enumerate(EYE_GEOMETRY_COMPONENT_ORDER):
        mine = data["masks"][:, 1 + index]
        other = data["masks"][:, 2 - index]
        params = np.full((rows, 5), np.nan, np.float32)
        success = np.zeros(rows, bool)
        reasons: list[str | None] = []
        ref = np.full(rows, np.nan, np.float32)
        wsum = np.full(rows, np.nan, np.float32)
        pos = np.full(rows, -1, np.int32)
        refc = np.full(rows, -1, np.int32)
        for row in range(rows):
            result = measure_mask_ellipse_darkness_weighted(
                data["pixels"][row] if data["available"][row] else None,
                mine[row],
                other[row],
                data["in_frame"][row],
                DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1,
            )
            success[row] = result.success
            if result.success:
                params[row] = result.ellipse
            reasons.append(result.failure_reason)
            ref[row], wsum[row] = result.reference_level, result.weight_sum
            pos[row], refc[row] = result.positive_weight_pixel_count, result.reference_pixel_count
        base = f"components/{component}"
        out[f"{base}/ellipse_params"] = project_subject_shape_ellipses(params, data["offsets"], success)
        out[f"{base}/ellipse_success"] = success
        out[f"{base}/failure_reason_bytes"] = contract.encode_eye_geometry_reasons(reasons)
        out[f"{base}/reference_level"] = ref
        out[f"{base}/weight_sum"] = wsum
        out[f"{base}/positive_weight_pixel_count"] = pos
        out[f"{base}/reference_pixel_count"] = refc
    return out


def _assert_identical(left: dict[str, np.ndarray], right: dict[str, np.ndarray]) -> None:
    assert set(left) == set(right)
    for path in left:
        assert left[path].dtype == right[path].dtype, path
        assert left[path].shape == right[path].shape, path
        assert left[path].tobytes() == right[path].tobytes(), path


@pytest.fixture
def small_shards(monkeypatch: pytest.MonkeyPatch) -> int:
    """Shrink the contract's shard to 512 rows so multi-shard runs stay small.

    The contract's layout owner and its validator read the same module global,
    so the run still validates against "the owner's" layout.
    """

    monkeypatch.setattr(contract, "EYE_GEOMETRY_ROWS_PER_SHARD", 512)
    return 512


# ---------------------------------------------------------------------------
# End to end, values, centres, reasons
# ---------------------------------------------------------------------------


def test_standalone_run_validates_and_matches_direct_calculation(tmp_path: Path) -> None:
    data = _synthetic_rows(12)
    source_root, output_root, summary = _produce(tmp_path, data)

    assert summary["status"] == "complete"
    assert summary["candidate_status"] == "pixels_verified_candidate"
    assert summary["output_mode"] == "standalone_output_store"
    assert validate_eye_geometry_run(output_root, RUN_NAME, source_root=source_root) == ()
    assert producer.validate_standalone_eye_geometry_run(
        tmp_path / "source.zarr", tmp_path / "out.zarr", RUN_NAME
    ) == ()

    arrays = _arrays(output_root)
    expected = _expected(data)
    _assert_identical({k: arrays[k] for k in expected}, expected)
    refined = source_root[f"refined_subject_masks_runs/{FIXTURE_REFINED_RUN}"]
    for name in ("instance_key", "source_crop_row_ids", "source_acquisition_frame_index"):
        np.testing.assert_array_equal(arrays[name], np.asarray(refined[name][:]))
    run = output_root[eye_geometry_run_path(RUN_NAME)]
    assert run.attrs["stage_selector_eligible"] is False
    parent_attrs = dict(output_root["analysis/eye_geometry_runs"].attrs)
    assert RUN_NAME not in {parent_attrs.get("latest"), parent_attrs.get("latest_complete")}
    # Nothing was written into the source archive.
    assert "analysis" not in source_root


# A v1 run of ``_synthetic_rows(12)``, captured on origin/main 36004437a before
# the v2 (pixel-edge) recipe was added: v1 output must never move.  The
# scientific identity digest is taken without ``numerical_environment`` (the
# installed library versions); the array digest covers every stored array's
# path, dtype, shape and bytes.
_V1_RUN_IDENTITY_WITHOUT_ENVIRONMENT_SHA256 = "f7d0e1d40ec27c181a40ab4135bf6547fbb28fcfa0e362cfc5c6638b1b633880"
_V1_RUN_COMPONENT_ATTRS_SHA256 = "c14623848cbea8c5c0982965a536033a467a415538eef447987e4d03bcf16ffb"
_V1_RUN_ARRAYS_SHA256 = "f75c23b4d3da54b5cbabd78f897a023099caa59b9efaae47e8adda6f2de4fd27"


def _arrays_sha256(arrays: dict[str, np.ndarray]) -> str:
    digest = hashlib.sha256()
    for path in sorted(arrays):
        values = arrays[path]
        digest.update(path.encode())
        digest.update(values.dtype.str.encode())
        digest.update(repr(values.shape).encode())
        digest.update(values.tobytes())
    return digest.hexdigest()


def test_v1_run_identity_attrs_and_arrays_are_pinned(tmp_path: Path) -> None:
    _source_root, output_root, _summary = _produce(tmp_path, _synthetic_rows(12))
    run = output_root[eye_geometry_run_path(RUN_NAME)]
    identity = dict(dict(run.attrs)["eye_geometry_scientific_identity"])
    identity.pop("numerical_environment")
    assert canonical_json_sha256(identity) == _V1_RUN_IDENTITY_WITHOUT_ENVIRONMENT_SHA256
    assert "stored_point_convention" not in identity["recipe"]["record"]
    component_attrs = {
        component: dict(run[f"components/{component}"].attrs) for component in EYE_GEOMETRY_COMPONENT_ORDER
    }
    assert canonical_json_sha256(component_attrs) == _V1_RUN_COMPONENT_ATTRS_SHA256
    assert _arrays_sha256(_arrays(output_root)) == _V1_RUN_ARRAYS_SHA256


def test_v2_run_is_the_v1_run_with_centres_on_the_pixel_edge_ruler(tmp_path: Path) -> None:
    data = _synthetic_rows(12)
    source_root, v1_root, _ = _produce(tmp_path, data, output_name="v1.zarr")
    _, v2_root, summary = _produce(
        tmp_path, data, output_name="v2.zarr", recipe_id=DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V2_ID
    )
    assert summary["status"] == "complete"
    assert validate_eye_geometry_run(v2_root, RUN_NAME, source_root=source_root) == ()
    assert producer.validate_standalone_eye_geometry_run(tmp_path / "source.zarr", tmp_path / "v2.zarr", RUN_NAME) == ()

    v1, v2 = _arrays(v1_root), _arrays(v2_root)
    params = {f"components/{component}/ellipse_params" for component in EYE_GEOMETRY_COMPONENT_ORDER}
    # Success, reasons, QC and row identity: v1's bytes.
    _assert_identical({k: v2[k] for k in set(v2) - params}, {k: v1[k] for k in set(v1) - params})
    for index, component in enumerate(EYE_GEOMETRY_COMPONENT_ORDER):
        path = f"components/{component}/ellipse_params"
        success = v1[f"components/{component}/ellipse_success"]
        assert success.sum() >= 4
        # Axes and angle unchanged; NaN rows stay NaN.
        assert v2[path][:, 2:].tobytes() == v1[path][:, 2:].tobytes()
        assert np.isnan(v2[path][~success]).all()
        # The ROI centre is the v1 ROI centre through raster_index_points_to_pixel_edge,
        # then translated by the same crop offsets (never shifted themselves).
        local = np.full((len(success), 5), np.nan, np.float32)
        for row in np.flatnonzero(success):
            local[row] = measure_mask_ellipse_darkness_weighted(
                data["pixels"][row],
                data["masks"][row, 1 + index],
                data["masks"][row, 2 - index],
                data["in_frame"][row],
            ).ellipse
        local[:, :2] = raster_index_points_to_pixel_edge(local[:, :2])
        expected = project_subject_shape_ellipses(local, data["offsets"], success)
        assert v2[path].tobytes() == expected.tobytes()
        # In source-camera pixels too: exactly v1's stored centre + 0.5 px per axis.
        np.testing.assert_array_equal(
            v2[path][success, :2], raster_index_points_to_pixel_edge(v1[path][success, :2])
        )

    run = v2_root[eye_geometry_run_path(RUN_NAME)]
    recipe = dict(run.attrs)["eye_geometry_scientific_identity"]["recipe"]
    assert recipe["recipe_id"] == DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V2_ID
    assert recipe["recipe_sha256"] == DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V2.digest
    assert recipe["record"][STORED_POINT_CONVENTION_KEY] == STORED_POINT_CONVENTION_CONTINUOUS_PIXEL_EDGE
    for component in EYE_GEOMETRY_COMPONENT_ORDER:
        attrs = dict(run[f"components/{component}"].attrs)
        assert attrs["ellipse_method"] == DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V2_ID
        assert attrs["ellipse_recipe_sha256"] == DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V2.digest
        assert attrs["ellipse_descriptor"] == contract.EYE_GEOMETRY_ELLIPSE_DESCRIPTOR


def test_standalone_run_cannot_validate_from_output_store_alone(tmp_path: Path) -> None:
    _source_root, output_root, _summary = _produce(tmp_path, _synthetic_rows(6))
    codes = {issue.code for issue in validate_eye_geometry_run(output_root, RUN_NAME)}
    assert {"refined_run_missing", "pixel_trace_invalid"} <= codes


def test_centres_are_translated_and_axes_unchanged(tmp_path: Path) -> None:
    data = _synthetic_rows(10)
    _source_root, output_root, _summary = _produce(tmp_path, data)
    arrays = _arrays(output_root)
    for index, component in enumerate(EYE_GEOMETRY_COMPONENT_ORDER):
        params = arrays[f"components/{component}/ellipse_params"]
        success = arrays[f"components/{component}/ellipse_success"]
        assert success[0] and success[8]
        for row in np.flatnonzero(success):
            local = measure_mask_ellipse_darkness_weighted(
                data["pixels"][row],
                data["masks"][row, 1 + index],
                data["masks"][row, 2 - index],
                data["in_frame"][row],
            ).ellipse
            expected_centre = (local[:2].astype(np.float64) + data["offsets"][row]).astype(np.float32)
            np.testing.assert_array_equal(params[row, :2], expected_centre)
            np.testing.assert_array_equal(params[row, 2:], local[2:])
        assert np.isnan(params[~success]).all()


def test_every_producer_failure_reason_lands_on_its_row(tmp_path: Path) -> None:
    data = _synthetic_rows(10)
    _source_root, output_root, _summary = _produce(tmp_path, data)
    arrays = _arrays(output_root)
    decoded = {
        component: decode_reason_bytes(arrays[f"components/{component}/failure_reason_bytes"])
        for component in EYE_GEOMETRY_COMPONENT_ORDER
    }
    seen = set()
    for row, (where, reason) in SPECIAL_ROWS.items():
        components = EYE_GEOMETRY_COMPONENT_ORDER if where == "both" else (where,)
        for component in components:
            assert decoded[component][row] == reason, (row, component)
            assert not arrays[f"components/{component}/ellipse_success"][row]
            assert np.isnan(arrays[f"components/{component}/ellipse_params"][row]).all()
            seen.add(reason)
    # weights_zero is unreachable through the producer: the recipe's weight
    # floor keeps every in-mask weight positive.
    assert seen == set(contract.DARKNESS_WEIGHTED_FAILURE_REASONS) - {"weights_zero"}
    left = "components/eye_left"
    # QC not reached stays at the sentinels; QC reached before a failure is kept.
    assert np.isnan(arrays[f"{left}/reference_level"][1])
    assert arrays[f"{left}/positive_weight_pixel_count"][1] == -1
    assert arrays[f"{left}/reference_pixel_count"][1] == -1
    assert arrays[f"{left}/reference_pixel_count"][6] == 0
    assert np.isnan(arrays[f"{left}/weight_sum"][6])
    assert arrays[f"{left}/positive_weight_pixel_count"][5] == 0
    assert np.isfinite(arrays[f"{left}/reference_level"][5])


# ---------------------------------------------------------------------------
# Blocking, parallelism, determinism, write ownership, boundedness
# ---------------------------------------------------------------------------


def _record_writes(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, Any]]:
    writes: list[tuple[str, Any]] = []
    original = zarr.Array.__setitem__

    def recording(self: Any, selection: Any, value: Any) -> None:
        writes.append((str(self.path), selection))
        original(self, selection, value)

    monkeypatch.setattr(zarr.Array, "__setitem__", recording)
    return writes


def _assert_whole_shard_writes(writes: list[tuple[str, Any]], rows: int) -> None:
    block = eye_geometry_write_row_block(rows)
    component_writes = [(p, s) for p, s in writes if "/components/" in p]
    assert component_writes
    seen: dict[str, set[int]] = {}
    for path, selection in writes:
        if selection is Ellipsis:
            continue  # whole array: every shard at once (row identity writer)
        assert isinstance(selection, slice), (path, selection)
        start, stop = selection.start, selection.stop
        assert start % block == 0 and stop == min(rows, start + block), (path, start, stop, block)
        assert start not in seen.setdefault(path, set()), f"{path} shard {start} written twice"
        seen[path].add(start)
    expected_starts = set(range(0, rows, block))
    for path in {p for p, _ in component_writes}:
        assert seen[path] == expected_starts, path


def test_multi_shard_writes_are_whole_shards_and_deterministic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, small_shards: int
) -> None:
    data = _synthetic_rows(1300, seed=3)
    _write_source(tmp_path / "source.zarr", data)
    assert eye_geometry_write_row_block(1300) == small_shards

    reference: dict[str, np.ndarray] | None = None
    for index, (compute_rows, workers) in enumerate(((1300, 1), (7, 1), (100, 2), (512, 3))):
        writes = _record_writes(monkeypatch)
        _source_root, output_root, summary = _produce(
            tmp_path,
            data,
            output_name=f"out_{index}.zarr",
            compute_rows=compute_rows,
            workers=workers,
        )
        monkeypatch.undo()
        monkeypatch.setattr(contract, "EYE_GEOMETRY_ROWS_PER_SHARD", small_shards)
        _assert_whole_shard_writes(writes, 1300)
        assert summary["write_blocks"] and all(
            (stop - start) in (small_shards, 1300 % small_shards) for start, stop in summary["write_blocks"]
        )
        arrays = _arrays(output_root)
        if reference is None:
            reference = arrays
            _assert_identical({k: arrays[k] for k in _expected(data)}, _expected(data))
        else:
            _assert_identical(arrays, reference)
        run = output_root[eye_geometry_run_path(RUN_NAME)]
        assert run["instance_key"].shards == (small_shards,)


def test_real_layout_two_shards_serial_and_parallel_identical(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = contract.EYE_GEOMETRY_ROWS_PER_SHARD + 300
    data = _synthetic_rows(rows, seed=5)
    _write_source(tmp_path / "source.zarr", data)
    outputs = []
    for index, workers in enumerate((1, 2)):
        writes = _record_writes(monkeypatch)
        _source_root, output_root, summary = _produce(
            tmp_path, data, output_name=f"real_{index}.zarr", workers=workers, compute_rows=4096
        )
        monkeypatch.undo()
        _assert_whole_shard_writes(writes, rows)
        # Each shard is written once; parallel completion order may differ.
        assert sorted(tuple(b) for b in summary["write_blocks"]) == [
            (0, contract.EYE_GEOMETRY_ROWS_PER_SHARD),
            (contract.EYE_GEOMETRY_ROWS_PER_SHARD, rows),
        ]
        outputs.append(_arrays(output_root))
    _assert_identical(outputs[0], outputs[1])


def test_each_block_reads_only_its_rows_and_eye_channels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, small_shards: int
) -> None:
    data = _synthetic_rows(1100, seed=1)
    reads: list[tuple[np.ndarray, list[int]]] = []
    original = MaskStore.read_dense

    def recording(self: MaskStore, rows: Any = None, channels: Any = None) -> np.ndarray:
        reads.append((np.asarray(rows), list(channels)))
        return original(self, rows=rows, channels=channels)

    monkeypatch.setattr(MaskStore, "read_dense", recording)
    provider = _provider(data)
    _produce(tmp_path, data, compute_rows=300, provider=provider)

    eye_channels = {LABELS.index("eye_left"), LABELS.index("eye_right")}
    expected_blocks = []
    for shard_start in range(0, 1100, small_shards):
        shard_stop = min(1100, shard_start + small_shards)
        expected_blocks += [(s, min(shard_stop, s + 300)) for s in range(shard_start, shard_stop, 300)]
    assert provider.reads == expected_blocks
    assert len(reads) == 2 * len(expected_blocks)
    for (rows, channels), (start, stop) in zip(reads, [b for b in expected_blocks for _ in (0, 1)]):
        np.testing.assert_array_equal(rows, np.arange(start, stop))
        assert len(channels) == 1 and channels[0] in eye_channels
        assert stop - start <= 300


# ---------------------------------------------------------------------------
# Pixel binding: verified, unverified, mismatch, lying provider
# ---------------------------------------------------------------------------


def test_unverified_provider_seals_pixels_unverified_candidate(tmp_path: Path) -> None:
    data = _synthetic_rows(6)
    source_root, output_root, summary = _produce(tmp_path, data, record_pixel_digest=False)
    assert summary["candidate_status"] == "pixels_unverified_candidate"
    assert summary["pixels_verified"] is False
    assert validate_eye_geometry_run(output_root, RUN_NAME, source_root=source_root) == ()


def _split_into_shard_runs(path: Path, bounds: list[tuple[int, int]]) -> list[str]:
    """Make the refined run trace to historical shard runs (one digest scope each)."""

    from fisheye.shared.subject_mask_attempt import build_subject_mask_scientific_identity

    root = zarr.open_group(str(path), mode="a", use_consolidated=False)
    refined = root[f"refined_subject_masks_runs/{FIXTURE_REFINED_RUN}"]
    keys = np.asarray(refined["instance_key"][:])
    del refined.attrs["subject_mask_scientific_identity"]
    paths = []
    for index, (lo, hi) in enumerate(bounds):
        shard_path = f"subject_mask_shard_runs/shard_{index}"
        shard = root.require_group(shard_path)
        shard.create_array("instance_key", data=keys[lo:hi])
        shard.create_array("source_crop_row_ids", data=np.arange(lo, hi, dtype=np.int64))
        shard.attrs["subject_mask_scientific_identity"] = build_subject_mask_scientific_identity(
            stage_kind="raw_subject_mask",
            model={"role": "fixture"},
            crop={"run_id": "crop_fixture"},
            pixels={"decoded_dtype": "uint8"},
            row_identity={"row_count": hi - lo},
            inference_contract={"segmenter": "fixture"},
            schema_version=1,
        )
        paths.append(shard_path)
    refined.attrs["source_subject_mask_shard_run_paths"] = paths
    return paths


def test_multiple_comparison_ranges_are_hashed_per_range(tmp_path: Path) -> None:
    data = _synthetic_rows(9)
    _write_source(tmp_path / "source.zarr", data, record_pixel_digest=False)
    shard_paths = _split_into_shard_runs(tmp_path / "source.zarr", [(0, 4), (4, 9)])
    provider = _provider(data, recorded=None, ranges=[(0, 4), (4, 9)])
    provider.comparisons = [dict(item, mask_run_path=path) for item, path in zip(provider.comparisons, shard_paths)]
    source_root, output_root, summary = _produce(
        tmp_path, data, record_pixel_digest=False, provider=provider, compute_rows=3
    )
    assert validate_eye_geometry_run(output_root, RUN_NAME, source_root=source_root) == ()
    identity = dict(output_root[eye_geometry_run_path(RUN_NAME)].attrs)["eye_geometry_scientific_identity"]
    consumed = [item["consumed_pixels_sha256"] for item in identity["pixel_source"]["comparisons"]]
    assert consumed == [_pixels_sha256(data["pixels"][0:4]), _pixels_sha256(data["pixels"][4:9])]
    assert summary["candidate_status"] == "pixels_unverified_candidate"


def _assert_unsealed(output_root: zarr.Group) -> None:
    run = output_root[eye_geometry_run_path(RUN_NAME)]
    attrs = dict(run.attrs)
    assert attrs["palette_run_completion_status"] == "failed"
    assert "palette_run_completed_at_utc" not in attrs
    codes = {issue.code for issue in validate_eye_geometry_run(output_root, RUN_NAME)}
    assert "run_incomplete" in codes


def test_pixel_digest_mismatch_aborts_and_leaves_run_unsealed(tmp_path: Path) -> None:
    data = _synthetic_rows(6)
    tampered = data["pixels"].copy()
    tampered[2, 0, 0] ^= 1
    provider = _provider(data, pixels=tampered)  # recorded digest is of the untampered pixels
    with pytest.raises(producer.EyeGeometryProducerError, match="Pixel binding refused"):
        _produce(tmp_path, data, provider=provider)
    _assert_unsealed(zarr.open_group(str(tmp_path / "out.zarr"), mode="r", use_consolidated=False))


def test_provider_claiming_other_consumed_digest_is_refused(tmp_path: Path) -> None:
    data = _synthetic_rows(6)
    provider = _provider(data, consumed_digest_override={0: "d" * 64})
    with pytest.raises(producer.EyeGeometryProducerError, match="differs from the pixels it returned"):
        _produce(tmp_path, data, provider=provider)
    _assert_unsealed(zarr.open_group(str(tmp_path / "out.zarr"), mode="r", use_consolidated=False))


def test_provider_returning_wrong_shape_aborts(tmp_path: Path) -> None:
    data = _synthetic_rows(6)

    class Short(InMemoryEyeGeometryPixelProvider):
        def read_rows(self, row_start: int, row_stop: int):  # type: ignore[override]
            block = super().read_rows(row_start, row_stop)
            return type(block)(block.pixels[:, :-1], block.in_frame[:, :-1], block.available)

    provider = Short(**{k: getattr(_provider(data), k) for k in (
        "pixels", "comparisons", "pixel_contract_name", "crop_run_reference", "in_frame", "available",
    )})
    with pytest.raises(EyeGeometryPixelProviderError, match="pixels must be uint8"):
        _produce(tmp_path, data, provider=provider)
    _assert_unsealed(zarr.open_group(str(tmp_path / "out.zarr"), mode="r", use_consolidated=False))


# ---------------------------------------------------------------------------
# Refusals before anything is written
# ---------------------------------------------------------------------------


def test_unregistered_recipe_is_refused_before_writing(tmp_path: Path) -> None:
    data = _synthetic_rows(4)
    with pytest.raises(ValueError, match="Unknown eye-geometry recipe"):
        _produce(tmp_path, data, recipe_id="darkness_weighted_second_moments_in_refined_mask_v0")
    output = zarr.open_group(str(tmp_path / "out.zarr"), mode="r", use_consolidated=False)
    assert "analysis" not in output


def test_existing_run_name_is_refused(tmp_path: Path) -> None:
    data = _synthetic_rows(4)
    _source_root, output_root, _summary = _produce(tmp_path, data)
    before = dict(output_root[eye_geometry_run_path(RUN_NAME)].attrs)
    with pytest.raises(producer.EyeGeometryProducerError, match="already exists \\(status 'complete'\\)\\.$"):
        _produce(tmp_path, data)
    after = zarr.open_group(str(tmp_path / "out.zarr"), mode="r", use_consolidated=False)
    assert dict(after[eye_geometry_run_path(RUN_NAME)].attrs) == before


def test_crash_debris_refusal_says_how_to_remove_it(tmp_path: Path) -> None:
    """A hard kill leaves a ``running`` run; the rerun refusal names the manual removal."""

    data = _synthetic_rows(4)
    output = tmp_path / "out.zarr"
    output_root = zarr.open_group(str(output), mode="a", use_consolidated=False)
    contract.create_eye_geometry_run_group(
        output_root,
        RUN_NAME,
        row_count=4,
        owner_uuid="0" * 32,
        refined_run_name=FIXTURE_REFINED_RUN,
        recipe=DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1,
    )
    debris = output.joinpath(*eye_geometry_run_path(RUN_NAME).split("/"))
    with pytest.raises(producer.EyeGeometryProducerError) as excinfo:
        _produce(tmp_path, data)
    message = str(excinfo.value)
    assert "status 'running'" in message and "unsealed" in message
    assert f"remove the directory {debris.resolve()}" in message
    # Following the instruction clears the name.
    import shutil

    shutil.rmtree(debris)
    _source_root, rerun_root, summary = _produce(tmp_path, data)
    assert summary["status"] == "complete"


def test_in_archive_output_is_refused(tmp_path: Path) -> None:
    data = _synthetic_rows(5)
    path = tmp_path / "source.zarr"
    _write_source(path, data)
    for root in (
        zarr.open_group(str(path), mode="a", use_consolidated=False),
        None,
    ):
        resolved = _resolved(path, data)
        output_root = root if root is not None else zarr.open_group(str(path), mode="a", use_consolidated=False)
        source = (
            producer.ResolvedEyeGeometrySource(**{**resolved.__dict__, "source_root": root})
            if root is not None
            else resolved
        )
        with pytest.raises(producer.EyeGeometryProducerError, match="standalone output store.*`import`"):
            producer.write_eye_geometry_run(
                source,
                output_root=output_root,
                pixel_provider=_provider(data),
                pixel_provider_record=contract.build_pixel_provider_record("custom", "python_callable_not_named"),
                recipe_id=RECIPE_ID,
                run_name=RUN_NAME,
            )
    after = zarr.open_group(str(path), mode="r", use_consolidated=False)
    assert "analysis" not in after


# ---------------------------------------------------------------------------
# Plan / apply / CLI (resolution patched to the stub source)
# ---------------------------------------------------------------------------


def _tree_state(path: Path) -> dict[str, tuple[int, int]]:
    if not path.exists():
        return {}
    return {
        str(p.relative_to(path)): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in sorted(path.rglob("*"))
    }


_CLI_DATA: dict[str, Any] = {}


def cli_provider_factory(context: Any) -> InMemoryEyeGeometryPixelProvider:
    assert context.row_count == _CLI_DATA["pixels"].shape[0]
    assert context.roi_shape_hw == (ROI, ROI)
    return _provider(_CLI_DATA)


@pytest.fixture
def patched_resolution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, np.ndarray]:
    data = _synthetic_rows(6)
    _write_source(tmp_path / "source.zarr", data)

    def resolve(source_root: Any, *, source_zarr_path: Any, **_kwargs: Any):
        resolved = _resolved(Path(source_zarr_path), data)
        return producer.ResolvedEyeGeometrySource(**{**resolved.__dict__, "source_root": source_root})

    monkeypatch.setattr(producer, "resolve_eye_geometry_producer_source", resolve)
    _CLI_DATA.clear()
    _CLI_DATA.update(data)
    return data


def test_plan_writes_nothing_and_estimates(tmp_path: Path, patched_resolution: dict[str, np.ndarray]) -> None:
    source = tmp_path / "source.zarr"
    output = tmp_path / "plan_out.zarr"
    before = _tree_state(source)
    plan = producer.plan_eye_geometry_run(
        source, custom_pixel_provider=True, run_name=RUN_NAME, recipe_id=RECIPE_ID, subject_mask_bundle_id=BUNDLE, output_zarr_path=output
    )
    assert _tree_state(source) == before
    assert not output.exists()
    assert plan["mutates_archive"] is False
    assert plan["row_count"] == 6 and plan["write_row_block"] == 6 and plan["write_block_count"] == 1
    assert plan["estimated_output_bytes_uncompressed"] == 6 * (24 + 2 * 101)
    assert plan["pixel_bytes_to_read"] == 6 * ROI * ROI
    with pytest.raises(producer.EyeGeometryProducerError, match="standalone output store.*is required"):
        producer.plan_eye_geometry_run(
            source, custom_pixel_provider=True, run_name=RUN_NAME, recipe_id=RECIPE_ID, subject_mask_bundle_id=BUNDLE, output_zarr_path=None
        )
    for inside in (source, source / "nested.zarr", tmp_path):
        with pytest.raises(producer.EyeGeometryProducerError, match="standalone store outside the source archive"):
            producer.plan_eye_geometry_run(
                source, custom_pixel_provider=True, run_name=RUN_NAME, recipe_id=RECIPE_ID, subject_mask_bundle_id=BUNDLE, output_zarr_path=inside
            )
    with pytest.raises(ValueError, match="Unknown eye-geometry recipe"):
        producer.plan_eye_geometry_run(
            source, custom_pixel_provider=True, run_name=RUN_NAME, recipe_id="nope", subject_mask_bundle_id=BUNDLE, output_zarr_path=output
        )
    assert _tree_state(source) == before and not output.exists()


def test_cli_plan_apply_validate_standalone(
    tmp_path: Path, patched_resolution: dict[str, np.ndarray], capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "source.zarr"
    output = tmp_path / "cli_out.zarr"
    common = [
        str(source), "--subject-mask-bundle-id", BUNDLE, "--run-name", RUN_NAME,
        "--recipe-id", RECIPE_ID, "--output-zarr", str(output), "--json",
        "--pixel-provider", f"{__name__}:cli_provider_factory",
    ]
    before = _tree_state(source)
    assert producer.main(["plan", *common]) == 0
    assert not output.exists() and _tree_state(source) == before
    assert producer.main(["apply", *common]) == 0
    assert _tree_state(source) == before
    capsys.readouterr()
    assert producer.main(["validate", str(source), "--output-zarr", str(output), "--run-name", RUN_NAME, "--json"]) == 0
    assert '"valid": true' in capsys.readouterr().out
    # The run records the custom provider and the exact module:factory string loaded.
    identity = dict(
        zarr.open_group(str(output), mode="r", use_consolidated=False)[eye_geometry_run_path(RUN_NAME)].attrs
    )["eye_geometry_scientific_identity"]
    assert identity["pixel_provider"] == {"kind": "custom", "factory": f"{__name__}:cli_provider_factory"}
    # A malformed --pixel-provider is refused before anything is written.
    with pytest.raises(producer.EyeGeometryProducerError, match="must be 'module:factory'"):
        producer.main(["apply", *common[:-1], "no_colon_here"])
    # A second plan now refuses the existing run name.
    with pytest.raises(producer.EyeGeometryProducerError, match="already exists"):
        producer.main(["plan", *common])
    # The by-name refined route and the in-archive mode no longer exist.
    for removed in (["--refined-run", FIXTURE_REFINED_RUN], ["--in-archive"]):
        with pytest.raises(SystemExit):
            producer.main(["plan", *common, *removed])


# ---------------------------------------------------------------------------
# Real resolver: canonical historical refined run, bundle-published run
# ---------------------------------------------------------------------------


def test_canonical_owner_refined_run_has_no_core_manifest_so_no_by_name_route(tmp_path: Path) -> None:
    """Why the by-name refined route was removed (see the bundle test for the other half).

    The canonical refined coordinate loader the by-name route used accepts
    only selector-eligible canonical runs carrying a publication owner; such
    a run (the canonical fixture) carries no core ``run_manifest``, which the
    eye-geometry contract requires.  Core-published runs are always
    selector-ineligible bundle members without that owner.
    """

    import shutil

    from fisheye.shared.refined_subject_mask_coordinate_publication import (
        REFINED_SUBJECT_MASK_PUBLICATION_OWNER_ATTR,
        load_persisted_refined_subject_mask_coordinate_surfaces,
    )
    from tests.unit.fisheye.subject_shape_test_fixtures import resolve_canonical_refined_archive_template

    archive = tmp_path / "canonical.zarr"
    shutil.copytree(resolve_canonical_refined_archive_template(), archive)
    root = zarr.open_group(str(archive), mode="r", use_consolidated=False)
    attrs = dict(root["refined_subject_masks_runs/r1"].attrs)
    assert isinstance(attrs.get(REFINED_SUBJECT_MASK_PUBLICATION_OWNER_ATTR), str)
    assert attrs.get("stage_selector_eligible") is True
    load_persisted_refined_subject_mask_coordinate_surfaces(root, "refined_subject_masks_runs/r1")
    assert "run_manifest" not in attrs
    with pytest.raises(TypeError):
        producer.resolve_eye_geometry_producer_source(  # type: ignore[call-arg]
            root, source_zarr_path=archive, refined_run="r1"
        )
    with pytest.raises(producer.EyeGeometryProducerError, match="subject-mask bundle"):
        producer.resolve_eye_geometry_producer_source(root, source_zarr_path=archive, subject_mask_bundle_id="")


def test_bundle_published_refined_run_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.unit.fisheye import test_subject_mask_recording_bundle_publication as bundle_tests
    from fisheye.shared.roi_pixel_contract import orange_mono_pynvvc_luma_pixel_contract

    draft = bundle_tests._draft(
        tmp_path,
        raw_parent="subject_mask_shard_runs",
        raw_slices={"raw_clip_a": slice(0, 2), "raw_clip_b": slice(2, 4)},
        refined_slices={"refined_clip_a": slice(0, 2), "refined_clip_b": slice(2, 4)},
    )
    bundle_tests._install_crop_v2(draft)
    bundle_tests._upgrade_workers_to_coordinate_science_v2(draft)
    analysis = tmp_path / "analysis.zarr"
    root = zarr.open_group(str(analysis), mode="w", zarr_format=3)
    root.attrs["recording_id"] = "crop_manifest_test"
    bundle_tests._install_source_camera_authorities(root, archive_path=analysis)
    bundle_tests._install_crop_v2(analysis)
    result = bundle_tests.publish_recording_subject_mask_bundle(
        analysis_zarr=analysis,
        draft_zarr=draft,
        crop_run="crop_001",
        raw_draft_parent="subject_mask_shard_runs",
        raw_draft_run="raw_clip_a",
        raw_draft_runs=("raw_clip_b", "raw_clip_a"),
        refined_draft_run="refined_clip_a",
        refined_draft_runs=("refined_clip_b", "refined_clip_a"),
        raw_run="raw_v4",
        refined_run="refined_v4",
        quality_run="quality_v4",
        bundle_id="bundle_v4",
        local_output_root=tmp_path / "outputs",
        quality_scratch_root=tmp_path / "quality_scratch",
        expected_work_units=tuple(
            {
                "work_unit_id": f"pytest_collection:clip_{start}",
                "work_unit_index": index,
                "source_clip_id": f"clip_{start}",
                "source_clip_index": index,
                "frame_start": start,
                "frame_stop": start + 2,
                "row_start": start,
                "row_stop": start + 2,
            }
            for index, start in enumerate((0, 2))
        ),
    )
    assert result["status"] == "complete"
    output = tmp_path / "eye_geometry_out.zarr"
    selection = dict(
        run_name=RUN_NAME,
        recipe_id=RECIPE_ID,
        subject_mask_bundle_id="bundle_v4",
        allow_inactive_subject_mask_bundle=True,
        output_zarr_path=output,
    )
    published = zarr.open_group(str(analysis), mode="r", use_consolidated=False)
    # Fixture limitation: the bundle fixture's strict crop declares a pytest
    # decode profile, which has no admitted pixel contract; stand in the
    # production luma contract for it so the trace reaches the scopes.
    original_authority = contract.authoritative_crop_roi_pixel_contract

    def crop_authority(group: Any, *, run_id: str) -> Any:
        if run_id == "crop_001":
            return orange_mono_pynvvc_luma_pixel_contract()
        return original_authority(group, run_id=run_id)

    monkeypatch.setattr(contract, "authoritative_crop_roi_pixel_contract", crop_authority)
    # Bundle-published core members carry no subject_mask_scientific_identity.
    assert "subject_mask_scientific_identity" not in published["refined_subject_masks_runs/refined_v4"].attrs
    # A published refined member is selector-ineligible and carries no canonical
    # refined publication owner: the canonical loader the removed by-name route
    # used refuses it, exactly as it refused every real refined run.
    from fisheye.shared.refined_subject_mask_coordinate_publication import (
        load_persisted_refined_subject_mask_coordinate_surfaces,
    )

    member_attrs = dict(published["refined_subject_masks_runs/refined_v4"].attrs)
    assert member_attrs["stage_selector_eligible"] is False and "run_manifest" in member_attrs
    with pytest.raises(Exception, match="unguessable publication owner|selector eligibility"):
        load_persisted_refined_subject_mask_coordinate_surfaces(published, "refined_subject_masks_runs/refined_v4")
    raw_path = "subject_mask_runs/raw_v4"
    assert contract.mask_run_recorded_pixels_sha256(published[raw_path]) is None

    # The contract ties the pixel scopes to the raw core member the refined core
    # manifest binds; the per-clip digests come from its receipt workers,
    # cross-checked against the refined run's own receipt workers.
    trace = contract.trace_pixel_digest_scopes(published, "refined_v4")
    assert [(s.row_start, s.row_stop, s.mask_run_path) for s in trace.scopes] == [
        (0, 2, raw_path),
        (2, 4, raw_path),
    ]
    assert [s.source_run_path for s in trace.scopes] == [
        "subject_mask_shard_runs/raw_clip_a",
        "subject_mask_shard_runs/raw_clip_b",
    ]
    assert {s.digest_evidence for s in trace.scopes} == {contract.DIGEST_EVIDENCE_RECEIPT_WORKER}
    assert all(s.traced for s in trace.scopes), [s.trace_detail for s in trace.scopes]
    assert [s.recorded_pixels_sha256 for s in trace.scopes] == ["b" * 64, "b" * 64]

    # Default pixel reader: the fixture's strict crop binds the full-frame
    # camera video (GPU only), so the plan refuses before anything is written.
    with pytest.raises(ValueError, match=r"4 of 4 rows .*pixel_source_requires_full_frame_gpu_decode"):
        producer.plan_eye_geometry_run(analysis, **selection)
    assert not output.exists()

    plan = producer.plan_eye_geometry_run(analysis, custom_pixel_provider=True, **selection)
    assert plan["refined_run_path"] == "refined_subject_masks_runs/refined_v4"
    assert plan["row_count"] == 4 and plan["roi_shape_hw"] == [8, 8]
    assert not output.exists()
    pixels = np.random.default_rng(0).integers(0, 256, size=(4, 8, 8), dtype=np.uint8)

    def factory_for(comparisons: list[dict[str, Any]]):
        def factory(context: Any) -> InMemoryEyeGeometryPixelProvider:
            assert context.refined_run_path == "refined_subject_masks_runs/refined_v4"
            return InMemoryEyeGeometryPixelProvider(
                pixels=pixels,
                comparisons=comparisons,
                pixel_contract_name=trace.pixel_contract_name,
                crop_run_reference=trace.crop_run_reference(),
                unverified_reason=UNVERIFIED_MASK_RUN_HAS_NO_PIXEL_DIGEST,
            )

        return factory

    # The provider cannot name the raw member as one unverified scope: the
    # validator re-traces two scopes with recorded digests.
    with pytest.raises(contract.EyeGeometryRunContractError, match="pixel_scope_mismatch"):
        producer.apply_eye_geometry_run(
            analysis,
            pixel_provider_factory=factory_for(
                [{"row_start": 0, "row_stop": 4, "mask_run_path": raw_path, "mask_run_recorded_pixels_sha256": None}]
            ),
            command="pytest bundle",
            **selection,
        )
    _assert_unsealed(zarr.open_group(str(output), mode="r", use_consolidated=False))
    # Naming the traced scopes with their recorded digests: the fixture's
    # recorded digests are not these pixels', so the run is refused.
    second = dict(selection, run_name="eye_geometry_2026-12-21_12-00-01")
    traced = [
        {"row_start": s.row_start, "row_stop": s.row_stop, "mask_run_path": s.mask_run_path,
         "mask_run_recorded_pixels_sha256": s.recorded_pixels_sha256}
        for s in trace.scopes
    ]
    with pytest.raises(producer.EyeGeometryProducerError, match="Pixel binding refused"):
        producer.apply_eye_geometry_run(analysis, pixel_provider_factory=factory_for(traced), command="pytest bundle", **second)
    assert "analysis" not in published or "eye_geometry_runs" not in published["analysis"]


def test_bundle_v5_published_refined_run_resolves_plans_and_traces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The producer from a raw-bound-quality bundle (manifest schema 5, the
    recording publisher's raw-agreement recipe): resolution, plan and the
    digest-scope trace work; apply is refused at the same point as from a
    v4 bundle (the fixture's recorded pixel digests are placeholders), and
    nothing is sealed.  The bundle is the v5 publisher test's fixture."""

    from fisheye.cluster.subject_masks.publish_recording_bundle import (
        publish_recording_subject_mask_bundle,
    )
    from fisheye.shared.roi_pixel_contract import orange_mono_pynvvc_luma_pixel_contract
    from fisheye.shared.zarr.subject_mask_bundle_publication import (
        SUBJECT_MASK_BUNDLE_RAW_BOUND_QUALITY_MANIFEST_SCHEMA_VERSION,
    )
    from fisheye.shared.zarr.subject_mask_core_publication import SubjectMaskCoreValidationMode
    from tests.unit.fisheye import test_subject_mask_quality_raw_binding as raw_binding
    from tests.unit.fisheye import test_subject_mask_recording_bundle_publication as rec

    raw_runs = ("raw_clip_a", "raw_clip_b")
    refined_runs = ("refined_clip_a", "refined_clip_b")
    draft = rec._draft(  # noqa: SLF001
        tmp_path,
        raw_parent="subject_mask_shard_runs",
        raw_slices={"raw_clip_a": slice(0, 2), "raw_clip_b": slice(2, 4)},
        refined_slices={"refined_clip_a": slice(0, 2), "refined_clip_b": slice(2, 4)},
        split_eye_registry=True,
    )
    raw_binding._rewrite_draft_surfaces(draft)  # noqa: SLF001
    rec._install_crop_v2(draft)  # noqa: SLF001
    rec._upgrade_workers_to_coordinate_science_v2(draft)  # noqa: SLF001
    contour_receipts = rec._install_worker_sampled_contours(draft, refined_runs=refined_runs)  # noqa: SLF001
    partitions = raw_binding._install_raw_bound_partitions(draft)  # noqa: SLF001
    raw_packages, refined_packages = rec._install_composable_final_layout_packages(  # noqa: SLF001
        draft, raw_runs=raw_runs, refined_runs=refined_runs
    )
    analysis = tmp_path / "analysis.zarr"
    root = zarr.open_group(str(analysis), mode="w", zarr_format=3)
    root.attrs["recording_id"] = "crop_manifest_test"
    rec._install_source_camera_authorities(root, archive_path=analysis)  # noqa: SLF001
    rec._install_crop_v2(analysis)  # noqa: SLF001
    result = publish_recording_subject_mask_bundle(
        analysis_zarr=analysis,
        draft_zarr=draft,
        crop_run="crop_001",
        raw_draft_parent="subject_mask_shard_runs",
        raw_draft_run=raw_runs[0],
        raw_draft_runs=raw_runs,
        refined_draft_run=refined_runs[0],
        refined_draft_runs=refined_runs,
        expected_work_units=tuple(
            {
                "work_unit_id": f"pytest_collection:clip_{2 * index}",
                "work_unit_index": index,
                "source_clip_id": f"clip_{2 * index}",
                "source_clip_index": index,
                "frame_start": 2 * index,
                "frame_stop": 2 * index + 2,
                "row_start": 2 * index,
                "row_stop": 2 * index + 2,
            }
            for index in range(2)
        ),
        core_validation_mode=SubjectMaskCoreValidationMode.PRODUCTION_COMPOSABLE,
        raw_final_layout_unit_packages=raw_packages,
        refined_final_layout_unit_packages=refined_packages,
        require_complete_final_layout_units=True,
        sampled_contour_worker_receipts=contour_receipts,
        require_worker_sampled_contours=True,
        sampled_contour_producer_commit="a" * 40,
        quality_partition_roots=partitions,
        require_worker_quality=True,
        quality_partition_producer_commit="b" * 40,
        raw_run="raw_v5",
        refined_run="refined_v5",
        quality_run="quality_v5",
        cache_run="cache_v5",
        bundle_id="bundle_v5",
        local_output_root=tmp_path / "outputs",
        quality_scratch_root=tmp_path / "scratch",
        quality_recipe=raw_binding.RAW_ID,
    )
    assert result["status"] == "complete"
    published = zarr.open_group(str(analysis), mode="r", use_consolidated=False)
    bundle_manifest = published["subject_mask_bundle_runs/bundle_v5"].attrs["run_manifest"]
    assert bundle_manifest["schema_version"] == SUBJECT_MASK_BUNDLE_RAW_BOUND_QUALITY_MANIFEST_SCHEMA_VERSION == 5

    # Same fixture limitation as the v4 test: the strict crop declares a
    # pytest decode profile with no admitted pixel contract.
    original_authority = contract.authoritative_crop_roi_pixel_contract

    def crop_authority(group: Any, *, run_id: str) -> Any:
        if run_id == "crop_001":
            return orange_mono_pynvvc_luma_pixel_contract()
        return original_authority(group, run_id=run_id)

    monkeypatch.setattr(contract, "authoritative_crop_roi_pixel_contract", crop_authority)

    resolved = producer.resolve_eye_geometry_producer_source(
        published,
        source_zarr_path=analysis,
        subject_mask_bundle_id="bundle_v5",
        allow_inactive_subject_mask_bundle=True,
    )
    assert resolved.refined_run_path == "refined_subject_masks_runs/refined_v5"
    assert resolved.subject_mask_bundle_id == "bundle_v5"
    assert resolved.row_count == 4
    raw_path = "subject_mask_runs/raw_v5"
    trace = contract.trace_pixel_digest_scopes(published, "refined_v5")
    assert [(s.row_start, s.row_stop, s.mask_run_path) for s in trace.scopes] == [
        (0, 2, raw_path),
        (2, 4, raw_path),
    ]
    assert all(s.traced for s in trace.scopes), [s.trace_detail for s in trace.scopes]

    output = tmp_path / "eye_geometry_out.zarr"
    selection = dict(
        run_name=RUN_NAME,
        recipe_id=RECIPE_ID,
        subject_mask_bundle_id="bundle_v5",
        allow_inactive_subject_mask_bundle=True,
        output_zarr_path=output,
    )
    plan = producer.plan_eye_geometry_run(analysis, custom_pixel_provider=True, **selection)
    assert plan["refined_run_path"] == "refined_subject_masks_runs/refined_v5"
    assert plan["row_count"] == 4 and plan["roi_shape_hw"] == [8, 8]
    assert not output.exists()

    pixels = np.random.default_rng(0).integers(0, 256, size=(4, 8, 8), dtype=np.uint8)
    traced = [
        {
            "row_start": s.row_start,
            "row_stop": s.row_stop,
            "mask_run_path": s.mask_run_path,
            "mask_run_recorded_pixels_sha256": s.recorded_pixels_sha256,
        }
        for s in trace.scopes
    ]

    def factory(context: Any) -> InMemoryEyeGeometryPixelProvider:
        assert context.refined_run_path == "refined_subject_masks_runs/refined_v5"
        return InMemoryEyeGeometryPixelProvider(
            pixels=pixels,
            comparisons=traced,
            pixel_contract_name=trace.pixel_contract_name,
            crop_run_reference=trace.crop_run_reference(),
            unverified_reason=UNVERIFIED_MASK_RUN_HAS_NO_PIXEL_DIGEST,
        )

    with pytest.raises(
        producer.EyeGeometryProducerError,
        match=r"^Pixel binding refused: Consumed pixels differ from the mask run's recorded digest; refusing\.$",
    ):
        producer.apply_eye_geometry_run(analysis, pixel_provider_factory=factory, command="pytest bundle v5", **selection)
    _assert_unsealed(zarr.open_group(str(output), mode="r", use_consolidated=False))
    after = zarr.open_group(str(analysis), mode="r", use_consolidated=False)
    assert "analysis" not in after or "eye_geometry_runs" not in after["analysis"]
