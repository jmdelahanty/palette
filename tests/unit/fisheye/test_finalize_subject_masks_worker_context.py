"""Shard workers must not be forked from the threaded finalizer driver.

A forked worker inherits OpenCV's thread-pool state without its threads; the
worker initializer's ``cv2.setNumThreads(1)`` then blocks forever
(``pthread_cond_destroy`` inside cv2, observed on LSF job 156888698,
2026-12-19: 16 workers idle for the whole one-hour queue limit).
"""

from __future__ import annotations

import ast
import inspect
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from fisheye.refinement import finalize_subject_masks as module


def test_worker_context_starts_fresh_interpreters() -> None:
    assert module._subject_mask_worker_process_context().get_start_method() == "spawn"


def test_every_process_pool_uses_the_worker_context() -> None:
    tree = ast.parse(inspect.getsource(module))
    pools = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "ProcessPoolExecutor"
    ]
    assert pools
    for call in pools:
        keywords = {keyword.arg: keyword.value for keyword in call.keywords}
        context = keywords.get("mp_context")
        assert isinstance(context, ast.Call), ast.dump(call)
        assert isinstance(context.func, ast.Name)
        assert context.func.id == "_subject_mask_worker_process_context"


def _worker_probe() -> int:
    return int(cv2.getNumThreads())


def test_worker_initializer_returns_after_driver_used_opencv_threads() -> None:
    # Make the driver's OpenCV pool live, as the finalizer driver's is.
    cv2.setNumThreads(4)
    image = np.zeros((2048, 2048), dtype=np.uint8)
    cv2.GaussianBlur(image, (31, 31), 0)
    with ProcessPoolExecutor(
        max_workers=2,
        mp_context=module._subject_mask_worker_process_context(),
        initializer=module._initialize_subject_mask_cpu_worker,
    ) as pool:
        results = [pool.submit(_worker_probe).result(timeout=120) for _ in range(2)]
    assert results == [1, 1]
