"""Run selection for the refined keypoint step row.

``recording_step_status`` is technical stage evidence: it says that a complete
run bound to the selected upstream run exists.  It does not say that the run
was reviewed, accepted, or activated.  The helpers here let reconciliation
recognise an immutable refined-keypoint snapshot, which binds its raw keypoint
run in ``source_bindings`` (owner: ``shared.zarr.refined_keypoint_manifest``)
instead of the historical flat ``source_keypoints_run`` attribute.

Only already-open group objects are read, so in-memory roots work.

Runs that the historical flat attributes already match are selected exactly
as before; the route here applies only where that resolver finds nothing.
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Tuple

from fisheye.shared.zarr.refined_keypoint_manifest import (
    REFINED_KEYPOINT_RUN_MANIFEST_ATTRIBUTE,
    refined_keypoint_source_bindings_from_manifest,
)
from fisheye.shared.zarr_run_completion import (
    is_run_complete_in_parent,
    is_run_selector_eligible,
)

# ``latest_selector`` prefix written by this module.
SNAPSHOT_SOURCE_MATCH_PREFIX = "snapshot_"

REFINED_KEYPOINT_SNAPSHOT_BINDING = "source_bindings.raw_keypoint_snapshot"
ACTIVATION_STATE_KEY = "authority_activation_state"
ACTIVATION_STATE_NOT_ACTIVATED = "not_activated"


def _attrs(group: object) -> Optional[Mapping[str, object]]:
    return getattr(group, "attrs", None)


def refined_keypoint_snapshot_source_run(
    parent: object, group: object
) -> Optional[str]:
    """Return the raw keypoint run bound by a complete refined snapshot.

    The binding counts only when the owner's parser accepts the exact
    ``source_bindings`` document, the sealed run manifest carries the same
    document, and the run is complete in its parent.  Anything else is
    reported as unbound, exactly like a run without a source attribute.
    """

    attrs = _attrs(group)
    if attrs is None:
        return None
    bindings = attrs.get("source_bindings")
    if not isinstance(bindings, Mapping):
        return None
    try:
        raw_run_id = refined_keypoint_source_bindings_from_manifest(bindings).raw_run_id
    except Exception:
        return None
    manifest = attrs.get(REFINED_KEYPOINT_RUN_MANIFEST_ATTRIBUTE)
    payload = manifest.get("payload") if isinstance(manifest, Mapping) else None
    if not isinstance(payload, Mapping) or payload.get("source_bindings") != bindings:
        return None
    try:
        complete = is_run_complete_in_parent(parent, group)
    except Exception:
        return None
    return raw_run_id if complete else None


def describe_refined_keypoint_snapshot_selection(
    parent: object,
    group: object,
    selection: str,
    *,
    flat_source_run: Optional[str],
) -> Tuple[str, Dict[str, object]]:
    """Name the selection route of a snapshot-bound refined keypoint run.

    Runs matched through a historical flat attribute are returned unchanged
    with no extra details, so their registry rows stay byte-identical.
    """

    if group is None or flat_source_run or not selection.startswith("source_match_"):
        return selection, {}
    source_run = refined_keypoint_snapshot_source_run(parent, group)
    if source_run is None:
        return selection, {}
    details: Dict[str, object] = {
        "source_keypoints_run": source_run,
        "source_keypoints_binding": REFINED_KEYPOINT_SNAPSHOT_BINDING,
    }
    if not is_run_selector_eligible(group):
        details[ACTIVATION_STATE_KEY] = ACTIVATION_STATE_NOT_ACTIVATED
    return f"{SNAPSHOT_SOURCE_MATCH_PREFIX}{selection}", details


__all__ = [
    "describe_refined_keypoint_snapshot_selection",
    "refined_keypoint_snapshot_source_run",
]
