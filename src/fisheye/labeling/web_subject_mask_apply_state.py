"""Run-wide mask Apply ownership and durable, source-bound successor offers."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np

TAIL_SUCCESSOR_EVENT = "mask_apply_tail_successor"
TAIL_OFFER_KEYS = (
    "tail_refresh_status",
    "tail_refresh_version",
    "tail_refresh_tasks",
    "tail_refresh_failures",
    "tail_refresh_valid_rows",
    "tail_refresh_training_eligible_rows",
    "tail_refresh_manual_point_count",
    "tail_refresh_mask_revision",
)
# A mask Apply on a native payload whose head points came from masks publishes
# no successor (see fisheye.training.mask_tail_apply_refresh). Its refusal is
# recorded as a TAIL_SUCCESSOR_EVENT so the editor shows it after a reload:
# ``after`` holds ``source_mask_run`` and a ``tail_refresh`` offer with exactly
# these keys, and no version, paths, source bindings or tasks. Re-approval
# tasks opened for versions the Apply left outdated are recorded in their own
# event (web_keypoint_mask_reapproval.TASK_OFFER_EVENT); the offer returned to
# the editor adds them as ``tail_refresh_tasks``, and outdated versions that
# are not approved yet (no task: approve, then re-approve them) as
# ``tail_refresh_outdated_unapproved``.
TAIL_REFRESH_MASK_HEAD_REFUSED = "not_supported_mask_head_source"
# The same record for a bound keypoint version in a point layout that has no
# successor (the 15-point layout; ``refuse_layout_without_successors``) and
# whose head points did not come from masks. Recorded before any task is
# superseded, so the Apply's effects complete instead of failing on every retry.
TAIL_REFRESH_LAYOUT_REFUSED = "not_supported_tail_layout"
TAIL_REFRESH_REFUSED_STATUSES = (TAIL_REFRESH_MASK_HEAD_REFUSED, TAIL_REFRESH_LAYOUT_REFUSED)
TAIL_REFUSAL_OFFER_KEYS = (
    "tail_refresh_status",
    "tail_refresh_detail",
    "tail_refresh_mask_revision",
)


def component_row_sha256(mask) -> str:
    """Digest of one component's binary row, as recorded on a mask save.

    A save made at an older run revision is still applicable when its
    component row is byte-identical to what the save was made against:
    the newer revision changed only other components (or other rows).
    """

    import hashlib
    import json

    values = (np.asarray(mask) > 0).astype(np.uint8)
    return hashlib.sha256(json.dumps(list(values.shape)).encode() + values.tobytes()).hexdigest()


def committed_by_this_apply(runtime, *, apply_id, checkpoint_revision, edit_revision, committed_mask, checkpoint_mask):
    """True when a retried apply finds its own committed canonical write.

    A crash between the revision write and SQLite finalization leaves the
    run one revision past the checkpoint and stamped with this apply id.
    The row must still hold exactly the checkpoint's mask.
    """

    if not (
        runtime.refined.group.attrs.get("edit_revision_last_apply_id") == apply_id
        and int(checkpoint_revision) + 1 == int(edit_revision)
    ):
        return False
    if not np.array_equal(np.asarray(committed_mask) > 0, np.asarray(checkpoint_mask) > 0):
        raise ValueError(f"Apply {apply_id} revision is committed but a row differs from its checkpoint.")
    return True


def classify_apply_checkpoints(runtime, checkpoints, *, apply_id, edit_revision, target_path, source_rowset_path):
    """Validate claimed checkpoints and split them into write, stale, and committed rows.

    Rows at the current revision get their edited stack prepared (one masks_roi
    chunk read per chunk).  Rows one revision behind that this apply already
    committed are verified pixel-exact.  Rows saved at another revision are
    written too when their component row still matches the recorded
    ``base_component_sha256``; other revision mismatches are stale.
    """

    from . import web_mask_absent as mask_absent
    from . import web_mask_tail_border as tail_border
    from .web_runtimes import _subject_mask_checkpoint_mask, _subject_mask_row_identity

    checkpoint_ids: list[str] = []
    applied_rows: list[int] = []
    edited_stacks: list[np.ndarray] = []
    before_area_total = 0
    after_area_total = 0
    stale_checkpoint_ids: list[str] = []
    stale_rows: list[int] = []
    committed_checkpoint_ids: list[str] = []
    committed_rows: list[int] = []
    tail_border_actions: list[dict[str, object]] = []
    marked_absent: list[bool] = []
    pixels_differ: list[bool] = []
    masks_array = runtime.refined.group["masks_roi"]
    tail_border.preflight_run(runtime)
    row_chunk: int | None = None
    cached_chunk_index = -1
    cached_chunk: np.ndarray | None = None
    scoped_row_set = set(int(value) for value in runtime.roi_indices.tolist())
    for checkpoint in checkpoints:
        checkpoint_target_path = str(checkpoint.get("target_run_path") or "")
        if checkpoint_target_path != target_path:
            raise ValueError(
                f"checkpoint target mismatch: expected {target_path}, got {checkpoint_target_path}"
            )
        checkpoint_source_rowset = str(checkpoint.get("source_rowset_path") or "")
        if checkpoint_source_rowset and checkpoint_source_rowset != source_rowset_path:
            raise ValueError(
                f"checkpoint source rowset mismatch: expected {source_rowset_path}, got {checkpoint_source_rowset}"
            )
        checkpoint_revision = int(checkpoint.get("target_edit_revision") or 0)
        roi_idx = int(checkpoint.get("roi_idx") or 0)
        if roi_idx not in scoped_row_set:
            raise ValueError(f"checkpoint row {roi_idx} is outside the active task row scope.")
        metadata = checkpoint.get("metadata")
        if checkpoint_revision != edit_revision:
            if committed_by_this_apply(
                runtime, apply_id=apply_id, checkpoint_revision=checkpoint_revision,
                edit_revision=edit_revision, committed_mask=masks_array[roi_idx, runtime.comp_idx],
                checkpoint_mask=_subject_mask_checkpoint_mask(checkpoint),
            ):
                committed_checkpoint_ids.append(str(checkpoint.get("checkpoint_id") or ""))
                committed_rows.append(roi_idx)
                continue
            # The run revision is shared by all components. A save whose own
            # component row is byte-identical to the base it was made against
            # is still applicable; without that recorded base it stays stale.
            base_sha = metadata.get("base_component_sha256") if isinstance(metadata, Mapping) else None
            if not (
                isinstance(base_sha, str)
                and base_sha
                and component_row_sha256(masks_array[roi_idx, runtime.comp_idx]) == base_sha
            ):
                stale_checkpoint_ids.append(str(checkpoint.get("checkpoint_id") or ""))
                stale_rows.append(roi_idx)
                continue
        if isinstance(metadata, Mapping):
            expected_identity = metadata.get("row_identity")
            if isinstance(expected_identity, Mapping):
                current_identity = _subject_mask_row_identity(runtime, roi_idx)
                for key, expected_value in expected_identity.items():
                    if key not in current_identity:
                        continue
                    if str(current_identity.get(key)) != str(expected_value):
                        raise ValueError(
                            f"checkpoint row identity mismatch for row {roi_idx}, field {key}: "
                            f"expected {expected_value}, got {current_identity.get(key)}"
                        )
        edited_mask = _subject_mask_checkpoint_mask(checkpoint)
        absent_flag = mask_absent.apply_row_flag(runtime, checkpoint, roi_idx=roi_idx, edited_mask=edited_mask)
        if row_chunk is None:
            row_chunk = int(masks_array.chunks[0])
        chunk_index = roi_idx // row_chunk
        if chunk_index != cached_chunk_index:
            chunk_start = chunk_index * row_chunk
            cached_chunk = np.asarray(
                masks_array[chunk_start:min(chunk_start + row_chunk, int(masks_array.shape[0]))],
                dtype=np.uint8,
            )
            cached_chunk_index = chunk_index
        assert cached_chunk is not None
        current_stack = cached_chunk[roi_idx - chunk_index * row_chunk]
        before_mask = (np.asarray(current_stack[runtime.comp_idx], dtype=np.uint8) > 0).astype(np.uint8)
        edited_stack, tail_action = tail_border.prepare_apply_row(runtime, checkpoint, roi_idx=roi_idx, current_stack=current_stack, before_mask=before_mask, edited_mask=edited_mask)
        if tail_action is not None:
            tail_border_actions.append(tail_action)
        checkpoint_ids.append(str(checkpoint.get("checkpoint_id") or ""))
        applied_rows.append(roi_idx)
        edited_stacks.append(edited_stack)
        marked_absent.append(absent_flag)
        pixels_differ.append(not np.array_equal(before_mask, edited_mask))
        before_area_total += int(before_mask.sum())
        after_area_total += int(edited_mask.sum())
    return SimpleNamespace(
        checkpoint_ids=checkpoint_ids,
        applied_rows=applied_rows,
        edited_stacks=edited_stacks,
        before_area_total=before_area_total,
        after_area_total=after_area_total,
        stale_checkpoint_ids=stale_checkpoint_ids,
        stale_rows=stale_rows,
        committed_checkpoint_ids=committed_checkpoint_ids,
        committed_rows=committed_rows,
        tail_border_actions=tail_border_actions,
        # One flag per row of ``applied_rows``; ``None`` when no written row is marked.
        marked_absent=mask_absent.writer_flags(marked_absent),
        # Rows of ``applied_rows`` for which the write leaves something else stored than is there now.
        changed_rows=rows_the_apply_changes(runtime, applied_rows, edited_stacks, marked_absent, pixels_differ),
        review_reopened=None,  # set by the Apply route when this write reopens an approved review
    )


def rows_the_apply_changes(runtime, rows, edited_stacks, marks, pixels_differ) -> list[int]:
    """Rows for which an Apply changes what an approval of the part covered.

    Three things count: the pixels, the absent mark, and whether the row
    counts as labelled. A row of a run made from a seed counts as labelled
    where ``seed_valid | edit_applied | marked_absent``, so a mark set on a
    row that stays empty, or an applied-edit flag the writer turns on for
    pixels it does not change, would make a row a training row under a
    standing approval. A re-saved identical mask with the same mark, on a row
    that counts as labelled the same way afterwards, is not a change.

    The flag is computed as the writer computes it (the written mask against
    the seed it keeps, else the source run's mask), only for rows that differ
    in nothing else. In a run that was never made from a seed every row
    counts as labelled whatever the flag says, so the flag is not looked at
    there: older runs hold rows whose mask differs from their source with the
    flag off, and re-saving one unchanged must not withdraw an approval. A run
    whose seed validity cannot be read is treated as the strict case: a flag
    the write would flip counts.
    """

    if not rows:
        return []
    from fisheye.shared import subject_mask_seed_validity as seed_validity
    from fisheye.tune import refined_subject_mask_review as review_mod

    from . import web_mask_absent as mask_absent

    group = runtime.refined.group
    name = runtime.component_name
    stored_marks = (
        seed_validity.marked_absent_cells(group, None, name, [int(row) for row in rows])
        if mask_absent.markable(name) else [False] * len(rows)
    )
    changed: list[int] = []
    same: list[int] = []
    for offset, row in enumerate(rows):
        if pixels_differ[offset] or bool(marks[offset]) != bool(stored_marks[offset]):
            changed.append(int(row))
        else:
            same.append(offset)
    if not same or "edit_applied" not in group:
        return changed
    try:
        terms = seed_validity.refined_run_row_validity_terms(group, None, [name])
    except seed_validity.SeedValidityError:
        seed_valid = None  # unreadable: strict
    else:
        if terms is None:
            return changed  # never made from a seed: the flag decides nothing
        seed_valid = np.asarray(terms.seed_valid, dtype=bool)[:, 0]
    flags = group["edit_applied"]
    for offset in same:
        row = int(rows[offset])
        if bool(marks[offset]) or (seed_valid is not None and bool(seed_valid[row])):
            continue  # labelled before and after, whatever the flag
        seed = review_mod._source_seed_mask_for_component(runtime.refined, name, row)  # type: ignore[attr-defined]
        if seed is None:
            seed = review_mod._source_mask_for_component(runtime.source, name, row)  # type: ignore[attr-defined]
        written = np.asarray(edited_stacks[offset][runtime.comp_idx], dtype=np.uint8)
        would_be_applied = not np.array_equal(written, np.asarray(seed, dtype=np.uint8))
        if would_be_applied != bool(np.asarray(flags[row, runtime.comp_idx])):
            changed.append(row)
    return sorted(changed)


def commit_mask_edit_revision(runtime, *, apply_id, revision):
    """Stamp the revision and its apply id in one metadata write."""

    attrs = {
        "edit_revision": int(revision),
        "edit_revision_updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "edit_revision_last_apply_id": apply_id,
    }
    if "mask_rle" in runtime.refined.group:
        attrs["mask_rle_stale_since_edit_revision"] = int(revision)
    runtime.refined.group.attrs.update(attrs)


def pending_mask_run_effects(store, runtime):
    if store is None:
        return []
    return store.list_pending_subject_mask_run_effects(
        zarr_path=runtime.zarr_path,
        refined_run=runtime.refined.run_name,
        task_id=runtime.task_id,
    )


def require_mask_apply_ownership(store, runtime, apply_id):
    """Recheck under the mask lock before pixels or secondary effects mutate."""
    for pending in pending_mask_run_effects(store, runtime):
        if pending["task_id"] != runtime.task_id or pending["apply_id"] != apply_id:
            raise RuntimeError(
                "Finish the pending mask Apply in task "
                + str(pending["task_id"])
                + " before changing this mask run."
            )


def tail_successor_event(store, runtime, *, apply_id=None, expected_mask_revision=None):
    """Resolve display evidence by exact Apply ID or latest event for this task.

    This offers a task, not scientific authority. Executing a pending effect
    additionally validates the recorded version before reusing its publication.
    """
    if store is None:
        return None
    if apply_id is not None:
        event = store.get_event_for_target(
            task_id=runtime.task_id,
            event_type=TAIL_SUCCESSOR_EVENT,
            target={"apply_id": str(apply_id)},
        )
    else:
        events = store.list_events(
            task_id=runtime.task_id,
            event_type=TAIL_SUCCESSOR_EVENT,
            limit=1,
        )
        event = events[0] if events else None
    if event is None:
        return None
    after = event.get("after") or {}
    refusal = _mask_head_refusal_event(
        event, runtime, apply_id=apply_id, expected_mask_revision=expected_mask_revision
    )
    if refusal is not False:
        return refusal
    binding = after.get("source_bindings") or {}
    proof = binding.get("mask_apply_refresh") or {}
    offer = after.get("tail_refresh")
    revision = expected_mask_revision
    if revision is None:
        revision = int(runtime.refined.group.attrs.get("edit_revision", 0))
    if proof.get("source_mask_edit_revision") != revision:
        if apply_id is None:
            return None  # An older offer must not represent the current edit.
        raise RuntimeError("Tail successor receipt has a different mask revision")
    if (
        not isinstance(offer, Mapping)
        or not all(key in offer for key in TAIL_OFFER_KEYS)
        or proof.get("source_mask_run")
        != f"refined_subject_masks_runs/{runtime.refined.run_name}"
        or proof.get("apply_id") != event.get("target", {}).get("apply_id")
        or (apply_id is not None and proof.get("apply_id") != str(apply_id))
        or offer.get("tail_refresh_mask_revision") != revision
        or offer.get("tail_refresh_status") != "complete"
    ):
        raise RuntimeError("Tail successor receipt has a conflicting source binding")
    return event


def _mask_head_refusal_event(event, runtime, *, apply_id, expected_mask_revision):
    """Validate a recorded refresh refusal; ``False`` if ``event`` is not one.

    A mask-head refusal must be on a run whose head points came from masks; a
    layout refusal must be on a run whose head points did not.

    Returns the event, ``None`` for an older refusal that must not represent
    the current edit, or raises like the successor checks do.
    """
    after = event.get("after") or {}
    offer = after.get("tail_refresh")
    if not (
        isinstance(offer, Mapping)
        and offer.get("tail_refresh_status") in TAIL_REFRESH_REFUSED_STATUSES
    ):
        return False
    from fisheye.shared.recovered_training_review_contract import (
        NATIVE_HEAD_SOURCE_MASKS,
        native_head_source,
    )

    revision = expected_mask_revision
    if revision is None:
        revision = int(runtime.refined.group.attrs.get("edit_revision", 0))
    if offer.get("tail_refresh_mask_revision") != revision:
        if apply_id is None:
            return None  # An older refusal must not represent the current edit.
        raise RuntimeError("Tail successor receipt has a different mask revision")
    target_apply_id = (event.get("target") or {}).get("apply_id")
    if (
        set(offer) != set(TAIL_REFUSAL_OFFER_KEYS)
        or not offer.get("tail_refresh_detail")
        or after.get("source_mask_run")
        != f"refined_subject_masks_runs/{runtime.refined.run_name}"
        or not target_apply_id
        or (apply_id is not None and target_apply_id != str(apply_id))
        or (
            native_head_source(runtime.refined.group.attrs.get("source_bindings") or {})
            == NATIVE_HEAD_SOURCE_MASKS
        )
        != (offer.get("tail_refresh_status") == TAIL_REFRESH_MASK_HEAD_REFUSED)
    ):
        raise RuntimeError("Tail successor receipt has a conflicting source binding")
    return event


def tail_successor_offer(store, runtime, *, apply_id=None, expected_mask_revision=None):
    event = tail_successor_event(
        store,
        runtime,
        apply_id=apply_id,
        expected_mask_revision=expected_mask_revision,
    )
    if event is None:
        return {}
    offer = event["after"]["tail_refresh"]
    if offer.get("tail_refresh_status") in TAIL_REFRESH_REFUSED_STATUSES:
        refusal = {key: offer[key] for key in TAIL_REFUSAL_OFFER_KEYS}
        from .web_keypoint_mask_reapproval import recorded_reapproval_offer

        # Re-approval tasks opened for approved versions this Apply left
        # outdated, and outdated versions that are not approved (no task).
        refusal.update(recorded_reapproval_offer(
            store,
            task_id=str(event.get("task_id") or runtime.task_id),
            apply_id=str((event.get("target") or {}).get("apply_id") or ""),
        ))
        return refusal
    result = {key: offer[key] for key in TAIL_OFFER_KEYS}
    if "tail_refresh_visible_endpoint_rows" in offer:
        result["tail_refresh_visible_endpoint_rows"] = offer["tail_refresh_visible_endpoint_rows"]
    return result
