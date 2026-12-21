"""Every CPU worker pool on the subject-mask path starts fresh interpreters.

Forked workers inherit OpenCV/OpenMP and Zarr thread-pool locks without the
threads that hold them and can block forever; the pool start method and the
per-worker native-thread caps have one owner,
``fisheye.shared.subject_mask_worker_pool``.  This test fails if a
``ProcessPoolExecutor`` in these modules is created without that context and
initializer, and runs real spawned pools on the publication and finalization
worker functions.
"""

from __future__ import annotations

import ast
from concurrent.futures import ProcessPoolExecutor
import inspect
from pathlib import Path

import cv2
import numpy as np
import pytest
import zarr

from fisheye.refinement import finalize_subject_masks
from fisheye.shared import mask_store
from fisheye.shared.refined_subject_component_contours import (
    sample_largest_external_contours_block,
)
from fisheye.shared.subject_mask_worker_pool import (
    SUBJECT_MASK_JOB_THREAD_ENV,
    initialize_subject_mask_worker,
    subject_mask_worker_process_context,
)
from fisheye.shared.zarr import subject_mask_cache_publication

_MASK_PATH_POOL_MODULES = (
    finalize_subject_masks,
    subject_mask_cache_publication,
    mask_store,
)
_CONTEXT_FUNCTIONS = {
    "subject_mask_worker_process_context",
    # The finalizer's private name delegates to the shared owner (asserted below).
    "_subject_mask_worker_process_context",
}
_INITIALIZERS = {"initialize_subject_mask_worker", "_initialize_subject_mask_cpu_worker"}


def test_owner_starts_fresh_interpreters_and_pins_job_threads() -> None:
    assert subject_mask_worker_process_context().get_start_method() == "spawn"
    assert (
        finalize_subject_masks._subject_mask_worker_process_context().get_start_method()
        == "spawn"
    )
    assert dict(SUBJECT_MASK_JOB_THREAD_ENV) == {
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }


@pytest.mark.parametrize(
    "module", _MASK_PATH_POOL_MODULES, ids=lambda module: module.__name__
)
def test_every_mask_path_pool_uses_the_owner(module) -> None:
    tree = ast.parse(inspect.getsource(module))
    pools = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "ProcessPoolExecutor"
    ]
    assert pools, module.__name__
    for call in pools:
        keywords = {keyword.arg: keyword.value for keyword in call.keywords}
        context = keywords.get("mp_context")
        assert isinstance(context, ast.Call), ast.dump(call)
        assert isinstance(context.func, ast.Name)
        assert context.func.id in _CONTEXT_FUNCTIONS
        initializer = keywords.get("initializer")
        assert isinstance(initializer, ast.Name), ast.dump(call)
        assert initializer.id in _INITIALIZERS


def _thread_probe() -> tuple[int, int]:
    return int(cv2.getNumThreads()), int(zarr.config.get("threading.max_workers"))


def test_spawned_worker_caps_native_threads_after_driver_used_opencv(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The job exports these before Python starts (SUBJECT_MASK_JOB_THREAD_ENV).
    # They matter beyond OpenMP itself: fisheye.tune.refined_subject_mask_review,
    # imported by the finalizer, calls cv2.setNumThreads(OMP_NUM_THREADS or 2)
    # at import time, i.e. after a worker initializer has run.
    for name, value in SUBJECT_MASK_JOB_THREAD_ENV.items():
        monkeypatch.setenv(name, value)
    cv2.setNumThreads(4)
    cv2.GaussianBlur(np.zeros((1024, 1024), dtype=np.uint8), (31, 31), 0)
    with ProcessPoolExecutor(
        max_workers=2,
        mp_context=subject_mask_worker_process_context(),
        initializer=initialize_subject_mask_worker,
    ) as pool:
        results = [pool.submit(_thread_probe).result(timeout=120) for _ in range(2)]
    assert results == [(1, 1), (1, 1)]


def _refined_source(tmp_path: Path) -> tuple[Path, np.ndarray]:
    rng = np.random.default_rng(5)
    masks = np.zeros((40, 2, 48, 48), dtype=np.uint8)
    for row in range(40):
        for channel in range(2):
            y, x = rng.integers(4, 40, 2)
            masks[row, channel, y : y + 6, x : x + 5] = 1
    masks[7] = 0
    root = zarr.open_group(str(tmp_path / "a.zarr"), mode="w", zarr_format=3)
    run = root.require_group("refined_subject_masks_runs").require_group("r1")
    run.create_array("masks_roi", data=masks, chunks=(8, 1, 48, 48))
    return tmp_path / "a.zarr", masks


def test_cache_worker_function_runs_in_a_spawned_pool(tmp_path: Path) -> None:
    source_root, masks = _refined_source(tmp_path)
    labels = ("subject_body", "eye_left")
    counts = {"subject_body": 32, "eye_left": 16}
    with ProcessPoolExecutor(
        max_workers=2,
        mp_context=subject_mask_worker_process_context(),
        initializer=initialize_subject_mask_worker,
    ) as pool:
        futures = [
            pool.submit(
                subject_mask_cache_publication._compute_sampled_contour_block,
                str(source_root),
                "r1",
                start,
                stop,
                labels,
                counts,
            )
            for start, stop in ((0, 24), (24, 40))
        ]
        results = [future.result(timeout=180) for future in futures]
    for start, stop, payload in results:
        for index, label in enumerate(labels):
            expected = sample_largest_external_contours_block(
                masks[start:stop, index], counts[label], min_points=2
            )
            prefix = f"components/{label}/sampled_contours"
            np.testing.assert_array_equal(
                payload[f"{prefix}/points_xy"].view(np.uint32),
                expected[0].view(np.uint32),
            )
            np.testing.assert_array_equal(payload[f"{prefix}/valid"], expected[1])
            np.testing.assert_array_equal(
                payload[f"{prefix}/source_point_count"], expected[2]
            )
