"""Write a training store's detector output for boxes no model run on it made.

A sampled training store's detector output (``detection_artifact_runs/<run>``)
is normally written by the registered model run on the store's own frames.
Other sources of boxes exist. The first is the rig's realtime detector, whose
box for every frame is in the recording's canonical crop ledger. Its boxes are
already in the source camera's full frame.

Such a source is a registered producer family in
``fisheye.shared.detection_producer_lifecycle`` and declares what made its
boxes in its source evidence (``producer``). This module is the one writer
for those families: the tool that reads the source calls it, and the existing
binder (``build_and_publish_sampled_training_detection``) binds the result.

Scores must be real confidences. The bound detector run is a canonical
detection table, which requires every score to be finite and within 0..1, so
a source without confidences (a box table) cannot be written here until that
question is decided.

It writes only the unbound output. It mints no keys and derives no pixel
boxes; the binder does that for every family.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sys
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from fisheye.shared.detection_producer_lifecycle import (
    DETECTION_ARTIFACT_RUN_FAMILY,
    TRAINING_LEDGER_MANIFEST_ID,
    TRAINING_LEDGER_PRODUCER_KIND,
    TRAINING_STORE_PRODUCER_SOURCE_EVIDENCE_ATTR,
    UNBOUND_ARTIFACT_RUN_BINDING_KEY,
    UNBOUND_PRODUCER_MANIFESTS,
    DetectionProducerAttempt,
    build_unbound_artifact_run_binding,
    publish_artifact_payload_inventory_seal,
    publish_empty_artifact_observation_proof,
    require_training_store_producer_declaration,
    stamp_unbound_artifact_numeric_semantics,
)
from fisheye.shared.run_provenance import build_run_provenance_from_stage_record
from fisheye.shared.stage_provenance import build_stage_provenance, write_stage_provenance
from fisheye.shared.system_metadata import get_environment_info, get_git_info
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.zarr_helpers import open_zarr_group_direct

TRAINING_DETECTION_PRODUCER_ARTIFACT_SCHEMA_ID = "palette.training_detection_artifact.v2"
TRAINING_STORE_REFERENCE_NODE_PATH = "raw_video/images_full"
SCORE_SEMANTICS_DETECTOR_CONFIDENCE = "detector_confidence"

# Producer kind -> the registered manifest its output is written under.
MANIFEST_ID_BY_PRODUCER_KIND: Mapping[str, str] = {
    TRAINING_LEDGER_PRODUCER_KIND: TRAINING_LEDGER_MANIFEST_ID,
}


def array_payload_sha256(values: np.ndarray) -> str:
    """Digest of an array's dtype, shape and bytes (``palette.ndarray_payload.v1``)."""

    array = np.asarray(values)
    if array.dtype.hasobject:
        raise ValueError("Artifact lineage arrays cannot use object dtype.")
    digest = hashlib.sha256()
    digest.update(b"palette.ndarray_payload.v1\x00")
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(b"\x00")
    digest.update(np.asarray(array.shape, dtype="<i8").tobytes())
    digest.update(np.ascontiguousarray(array).tobytes(order="C"))
    return digest.hexdigest()


def _close_store(node: Any) -> None:
    close = getattr(getattr(node, "store", None), "close", None)
    if callable(close):
        close()


def _rows(
    *,
    n_frames: int,
    frame_indices: Any,
    bbox_norm_coords: Any,
    scores: Any,
    class_ids: Any,
    score_semantics: str,
    declared_class_id: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    frames = np.asarray(frame_indices)
    boxes = np.asarray(bbox_norm_coords, dtype=np.float64)
    confidences = np.asarray(scores, dtype=np.float32)
    classes = np.asarray(class_ids)
    count = int(frames.shape[0]) if frames.ndim == 1 else -1
    if (
        frames.ndim != 1
        or boxes.shape != (count, 4)
        or confidences.shape != (count,)
        or classes.shape != (count,)
    ):
        raise ValueError("Detector output rows do not share one row count.")
    if count and (
        not np.issubdtype(frames.dtype, np.integer)
        or not np.issubdtype(classes.dtype, np.integer)
    ):
        raise ValueError("frame_indices and class_ids must be integers.")
    frames = frames.astype(np.int32, copy=False) if count else frames.astype(np.int32)
    classes = classes.astype(np.int32, copy=False) if count else classes.astype(np.int32)
    if count and (int(frames.min()) < 0 or int(frames.max()) >= n_frames):
        raise ValueError("frame_indices leave the store's sampled frame axis.")
    if count and np.any(frames[1:] < frames[:-1]):
        raise ValueError("Detector output rows must be ordered by frame.")
    if count and np.any(classes != declared_class_id):
        raise ValueError(
            "Every box must carry the one class index the producer declares "
            f"(producer.class_id = {declared_class_id})."
        )
    if not np.isfinite(boxes).all() or (count and np.any(boxes[:, 2:] <= 0.0)):
        raise ValueError("Boxes must be finite with positive width and height.")
    if count:
        left = boxes[:, 0] - boxes[:, 2] / 2.0
        right = boxes[:, 0] + boxes[:, 2] / 2.0
        top = boxes[:, 1] - boxes[:, 3] / 2.0
        bottom = boxes[:, 1] + boxes[:, 3] / 2.0
        if np.any(left < 0.0) or np.any(top < 0.0) or np.any(right > 1.0) or np.any(bottom > 1.0):
            raise ValueError(
                "A box leaves the frame. The producer must leave such a frame "
                "without a row and count it; nothing is clipped here."
            )
    if score_semantics != SCORE_SEMANTICS_DETECTOR_CONFIDENCE:
        raise ValueError(
            f"Unknown score_semantics {score_semantics!r}; a detector output "
            f"here must carry {SCORE_SEMANTICS_DETECTOR_CONFIDENCE!r}."
        )
    if count and (
        not np.isfinite(confidences).all()
        or float(confidences.min()) < 0.0
        or float(confidences.max()) > 1.0
    ):
        raise ValueError("Detector confidences must be finite and within 0..1.")
    return frames, boxes, confidences, classes


def write_training_store_detection_artifact(
    training_zarr: str | Path,
    *,
    run_name: str,
    producer: Mapping[str, Any],
    frame_indices: Any,
    bbox_norm_coords: Any,
    scores: Any,
    class_ids: Any,
    detection_method: str,
    parameters: Optional[Mapping[str, Any]] = None,
    argv: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    """Write one unbound detector output declared by ``producer``.

    ``producer`` is the source's own identity: ``kind`` (a registered producer
    kind), ``score_semantics``, and the digests and descriptions that kind
    requires. Boxes are normalized centre/size in the source camera's full
    frame, one row per box, ordered by the store's sampled frame index.
    """

    path = Path(training_zarr).expanduser().resolve()
    kind = str(producer.get("kind") or "")
    manifest_id = MANIFEST_ID_BY_PRODUCER_KIND.get(kind)
    if manifest_id is None:
        raise ValueError(
            f"Unknown detector-output producer kind {kind!r}; registered kinds: "
            f"{sorted(MANIFEST_ID_BY_PRODUCER_KIND)}."
        )
    manifest = UNBOUND_PRODUCER_MANIFESTS[manifest_id]
    # Everything that can be refused is refused before a run is started, so a
    # malformed request leaves no failed run in the store.
    require_training_store_producer_declaration(
        manifest.source_evidence_schema_id, producer
    )
    score_semantics = str(producer.get("score_semantics") or "")

    # Imported here: the binder module imports this one for its digest helper.
    from fisheye.shared.zarr.sampled_training_detection_publication import (
        _mapping_from_archive,
    )

    read_root, raw, mapping, dimensions = _mapping_from_archive(path)
    mapping_sha256 = array_payload_sha256(np.asarray(raw["original_frame_indices"][:]))
    recording_id = str(read_root.attrs.get("recording_id") or "")
    _close_store(read_root)
    if not recording_id:
        raise ValueError("The training store does not name its recording (recording_id).")
    if producer.get("recording_id") != recording_id:
        raise ValueError(
            f"The producer read recording {producer.get('recording_id')!r} but "
            f"the training store is for {recording_id!r}."
        )
    n_frames = int(dimensions.n_frames)
    frames, boxes, confidences, classes = _rows(
        n_frames=n_frames,
        frame_indices=frame_indices,
        bbox_norm_coords=bbox_norm_coords,
        scores=scores,
        class_ids=class_ids,
        score_semantics=score_semantics,
        declared_class_id=int(producer["class_id"]),
    )
    row_count = int(frames.shape[0])
    source_frames = mapping[frames.astype(np.int64, copy=False)].astype(np.int64)
    frame_counts = np.bincount(frames.astype(np.int64), minlength=n_frames).astype(np.int32)
    width, height = int(dimensions.source_width), int(dimensions.source_height)

    evidence = {
        "schema_id": manifest.source_evidence_schema_id,
        "status": "unbound_source_evidence",
        # The store this output was written into. The binder refuses the
        # output in any store that is for another recording.
        "recording_id": recording_id,
        "reference_node_path": TRAINING_STORE_REFERENCE_NODE_PATH,
        "source_camera_extent": {"width": width, "height": height, "units": "pixels"},
        "frame_row_count": n_frames,
        "original_frame_mapping": {
            "array_path": "raw_video/original_frame_indices",
            "direction": manifest.source_mapping_direction,
            "source_payload_sha256": mapping_sha256,
        },
        "producer": dict(producer),
        UNBOUND_ARTIFACT_RUN_BINDING_KEY: build_unbound_artifact_run_binding(
            manifest_id=manifest_id,
            reference_node_path=TRAINING_STORE_REFERENCE_NODE_PATH,
            reference_width=width,
            reference_height=height,
            source_frame_count=n_frames,
            source_mapping_sha256=mapping_sha256,
        ),
    }
    evidence_sha256 = canonical_json_sha256(evidence)
    now = datetime.now(timezone.utc).isoformat()
    resolved_parameters = dict(parameters or {})
    summary = {
        "sampled_frames": n_frames,
        "detection_rows": row_count,
        "frames_with_zero_detections": int(np.count_nonzero(frame_counts == 0)),
        "frames_with_one_detection": int(np.count_nonzero(frame_counts == 1)),
        "frames_with_multiple_detections": int(np.count_nonzero(frame_counts > 1)),
    }

    root = open_zarr_group_direct(path, mode="a")
    attempt: DetectionProducerAttempt | None = None
    try:
        attempt = DetectionProducerAttempt.begin_unbound_artifact(
            root,
            run_name=run_name,
            semantic_manifest_id=manifest_id,
            stage="training_detection_artifact",
            strict_integrity_required=True,
        )
        run = attempt.run
        resolved_run_name = attempt.run_name
        row_chunk = max(1, min(max(1, row_count), 16384))
        frame_chunk = max(1, min(n_frames, 16384))
        payload = {
            "artifact_row_id": (np.arange(row_count, dtype=np.uint64), (row_chunk,)),
            "frame_indices": (frames, (row_chunk,)),
            "bbox_norm_coords": (boxes, (row_chunk, 4)),
            "scores": (confidences, (row_chunk,)),
            "class_ids": (classes, (row_chunk,)),
            "frame_counts": (frame_counts, (frame_chunk,)),
            "n_detections": (frame_counts, (frame_chunk,)),
            "source_frame_indices": (source_frames, (row_chunk,)),
        }
        for name, (values, chunks) in payload.items():
            run.create_array(name, data=values, chunks=chunks)
        run.attrs.update(
            {
                "schema_id": TRAINING_DETECTION_PRODUCER_ARTIFACT_SCHEMA_ID,
                "detect_timestamp_utc": now,
                "detection_method": str(detection_method),
                "detection_source": kind,
                "producer_kind": kind,
                "source_original_frame_indices_available": True,
                "artifact_row_identity": "dense_run_local_uint64_v1",
                TRAINING_STORE_PRODUCER_SOURCE_EVIDENCE_ATTR: evidence,
                f"{TRAINING_STORE_PRODUCER_SOURCE_EVIDENCE_ATTR}_sha256": evidence_sha256,
                "parameters": resolved_parameters,
                "summary_statistics": summary,
            }
        )
        for name, profile_id in manifest.array_profiles:
            stamp_unbound_artifact_numeric_semantics(
                run[name],
                semantic_profile_id=profile_id,
                reference_node_path=TRAINING_STORE_REFERENCE_NODE_PATH,
                reference_width=width,
                reference_height=height,
                source_frame_count=n_frames,
                source_sha256=evidence_sha256,
                source_mapping_sha256=(
                    mapping_sha256 if name in manifest.source_mapping_array_names else None
                ),
            )
        if row_count == 0:
            publish_empty_artifact_observation_proof(
                run,
                source_frame_count=n_frames,
                row_array_names=manifest.row_array_names,
                full_domain_evidence={
                    "coverage_status": "full_source_domain_validated",
                    "source_frame_count": n_frames,
                    "producer_kind": kind,
                    "source_evidence_sha256": evidence_sha256,
                },
            )
        seal = publish_artifact_payload_inventory_seal(run, source_frame_count=n_frames)
        artifact_path = f"{DETECTION_ARTIFACT_RUN_FAMILY}/{resolved_run_name}"
        git_info = get_git_info(Path(__file__).resolve().parents[4])
        env_info = get_environment_info(
            include_all_packages=False, disk_path=str(path), collect_ip=False
        )
        provenance = build_stage_provenance(
            stage="detect",
            command=" ".join(str(item) for item in (argv or sys.argv)),
            created_at_utc=now,
            version=git_info.get("short_hash") or git_info.get("commit_hash"),
            git=git_info,
            environment=env_info.get("environment"),
            platform=env_info.get("platform"),
            parameters=resolved_parameters,
            inputs={
                "zarr_path": str(path),
                "producer_kind": kind,
                "source_evidence_sha256": evidence_sha256,
            },
            artifacts={
                "detection_artifact_run": artifact_path,
                "artifact_payload_inventory_seal_sha256": run.attrs[
                    "artifact_payload_inventory_seal_sha256"
                ],
                "artifact_payload_row_count": seal["row_count"],
            },
        )
        write_stage_provenance(run, provenance)
        attempt.complete(
            run_provenance=build_run_provenance_from_stage_record(provenance),
        )
    except BaseException as exc:
        try:
            if attempt is not None:
                attempt.fail(exc)
        finally:
            _close_store(root)
        raise
    _close_store(root)
    return {
        "ok": True,
        "zarr_path": str(path),
        "artifact_run": resolved_run_name,
        "artifact_path": f"{DETECTION_ARTIFACT_RUN_FAMILY}/{resolved_run_name}",
        "producer_kind": kind,
        "manifest_id": manifest_id,
        "source_evidence_sha256": evidence_sha256,
        "summary_statistics": summary,
    }


__all__ = [
    "MANIFEST_ID_BY_PRODUCER_KIND",
    "SCORE_SEMANTICS_DETECTOR_CONFIDENCE",
    "TRAINING_DETECTION_PRODUCER_ARTIFACT_SCHEMA_ID",
    "TRAINING_STORE_REFERENCE_NODE_PATH",
    "array_payload_sha256",
    "write_training_store_detection_artifact",
]
