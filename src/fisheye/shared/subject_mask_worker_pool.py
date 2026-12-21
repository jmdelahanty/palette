"""Process-pool start method and native thread caps for subject-mask workers.

One owner for how inference, finalization and publication start CPU worker
processes on the subject-mask path:

* workers are fresh interpreters (``spawn``), never forks of the driver.  The
  driver has opened Zarr stores (an event-loop thread plus codec pools) and
  OpenCV's OpenMP pool by the time it creates a pool; a forked child inherits
  locks held by those threads with no thread to release them and can block
  forever (observed 2026-12-19: 16 forked finalizer workers idle for an hour);
* every worker caps OpenCV and Zarr to one thread, because one process owns
  one CPU slot.  Uncapped, OpenCV's OpenMP pool oversubscribes the host
  (CPU/wall 12.6-13.9 on 16 visible CPUs) and Zarr's pool adds ~190 MB per
  worker;
* the job environment pins OpenMP/BLAS pools before Python starts
  (:data:`SUBJECT_MASK_JOB_THREAD_ENV`), since those pools are sized at
  library load time.
"""

from __future__ import annotations

import multiprocessing
from multiprocessing.context import BaseContext
from typing import Mapping

import zarr

SUBJECT_MASK_WORKER_START_METHOD = "spawn"

# Exported before the Python interpreter starts (LSF runtime --env).
SUBJECT_MASK_JOB_THREAD_ENV: Mapping[str, str] = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}


def subject_mask_worker_process_context() -> BaseContext:
    """Multiprocessing context for every subject-mask CPU worker pool."""

    return multiprocessing.get_context(SUBJECT_MASK_WORKER_START_METHOD)


def cap_subject_mask_native_threads() -> None:
    """One OpenCV thread and one Zarr worker thread in this process.

    Used as the pool initializer in every worker and by drivers before their
    first OpenCV call.
    """

    import cv2

    cv2.setNumThreads(1)
    zarr.config.set({"threading.max_workers": 1})


def cap_subject_mask_driver_opencv_threads() -> None:
    """One OpenCV thread in a driver process, before its first OpenCV call.

    Drivers keep Zarr's thread pool (their band writers rely on it); only
    OpenCV's OpenMP pool is capped, since its idle spinning slowed the
    driver's own OpenCV calls (connectedComponents 89 -> 145 us).
    """

    import cv2

    cv2.setNumThreads(1)


def initialize_subject_mask_worker() -> None:
    """Process-pool initializer for subject-mask CPU workers."""

    cap_subject_mask_native_threads()


__all__ = [
    "SUBJECT_MASK_JOB_THREAD_ENV",
    "SUBJECT_MASK_WORKER_START_METHOD",
    "cap_subject_mask_driver_opencv_threads",
    "cap_subject_mask_native_threads",
    "initialize_subject_mask_worker",
    "subject_mask_worker_process_context",
]
