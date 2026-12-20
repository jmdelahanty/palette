"""Run selection for the refined keypoint and refined subject-mask step rows.

``recording_step_status`` is technical stage evidence: it says that a complete
run bound to the selected upstream run exists.  It does not say that the run
was reviewed, accepted, or activated.  The helpers here let reconciliation
recognise runs whose upstream binding is recorded by the current publication
contracts instead of the historical flat ``source_*_run`` attributes:

* an immutable refined-keypoint snapshot binds its raw keypoint run in
  ``source_bindings`` (owner: ``shared.zarr.refined_keypoint_manifest``);
* a published refined subject-mask core carries no flat source attribute; its
  raw run is bound by the recording-level bundle manifest (owner:
  ``shared.zarr.subject_mask_bundle_publication``).

Only already-open group objects are read, so in-memory roots work.  The
path-based bundle admission and the root ``subject_mask_authority`` envelope
are not evaluated here: no owner exposes a resolver for an open root.  When
that envelope is present the bundle route therefore refuses to choose a
member instead of guessing which bundle the authority selected.

Runs that the historical flat attributes already match are selected exactly
as before; the routes here apply only where that resolver finds nothing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Optional, Tuple

from fisheye.shared.zarr.refined_keypoint_manifest import (
    REFINED_KEYPOINT_RUN_MANIFEST_ATTRIBUTE,
    refined_keypoint_source_bindings_from_manifest,
)
from fisheye.shared.zarr.refined_subject_mask_extensions import (
    REFINED_SUBJECT_MASK_DRAFT_AUDIT_MANIFEST_ATTRIBUTE,
)
from fisheye.shared.zarr.subject_mask_bundle_publication import (
    SUBJECT_MASK_BUNDLE_AUTHORITY_ATTR,
    SUBJECT_MASK_BUNDLE_FAMILY,
    SUBJECT_MASK_BUNDLE_MANIFEST_ATTRIBUTE,
    validate_subject_mask_bundle_manifest,
)
from fisheye.shared.zarr.subject_mask_core_publication import (
    SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE,
)
from fisheye.shared.zarr_run_completion import (
    is_run_complete_in_parent,
    is_run_selector_eligible,
)

# ``latest_selector`` values written by this module.
SNAPSHOT_SOURCE_MATCH_PREFIX = "snapshot_"
SELECTOR_BUNDLE_MEMBER_INACTIVE = "subject_mask_bundle_member_inactive"
SELECTOR_BUNDLE_SOURCE_MISMATCH = "subject_mask_bundle_source_mismatch"
SELECTOR_BUNDLE_UNUSABLE = "subject_mask_bundle_unusable"
SELECTOR_BUNDLE_AMBIGUOUS = "subject_mask_bundle_ambiguous"
SELECTOR_AUTHORITY_UNRESOLVED = "subject_mask_authority_unresolved"

REFINED_KEYPOINT_SNAPSHOT_BINDING = "source_bindings.raw_keypoint_snapshot"
SUBJECT_MASK_BUNDLE_BINDING = "subject_mask_bundle_manifest"
ACTIVATION_STATE_KEY = "authority_activation_state"
ACTIVATION_STATE_NOT_ACTIVATED = "not_activated"

# Results of the historical flat-attribute resolver that carry no information
# about a refined run, so a bundle diagnosis is the more accurate report.
_UNINFORMATIVE_FLAT_SELECTORS = frozenset({"none", "source_mismatch_missing_attr"})

SourceRunResolution = Tuple[
    Optional[str], Optional[object], str, Optional[str], Optional[str]
]


def _attrs(group: object) -> Optional[Mapping[str, object]]:
    return getattr(group, "attrs", None)


def _group_names(parent: object) -> List[str]:
    if parent is None:
        return []
    try:
        if hasattr(parent, "group_keys"):
            names = [str(name) for name in parent.group_keys()]  # type: ignore[attr-defined]
        else:
            names = [str(name) for name in parent.keys()]  # type: ignore[attr-defined]
    except Exception:
        return []
    return sorted(name for name in names if name)


def _child(parent: object, name: str) -> Optional[object]:
    try:
        if name in parent:  # type: ignore[operator]
            return parent[name]  # type: ignore[index]
    except Exception:
        return None
    return None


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


def is_refined_subject_mask_worker_draft(group: object) -> bool:
    """Whether a refined child is a finalizer worker draft, not a publication.

    The finalizer binds its editable-draft audit manifest only to the
    production-proof worker output, which it creates individually
    selector-ineligible and from which a later publication seals the refined
    core.  The run name is not consulted: retry drafts do not share one
    suffix.
    """

    attrs = _attrs(group)
    if attrs is None:
        return False
    try:
        return (
            REFINED_SUBJECT_MASK_DRAFT_AUDIT_MANIFEST_ATTRIBUTE in attrs
            and not is_run_selector_eligible(group)
        )
    except Exception:
        return False


class _RunsParentView:
    """Read-only view of a runs parent that hides some child runs."""

    def __init__(self, parent: object, hidden: frozenset[str]) -> None:
        self._parent = parent
        self._hidden = hidden

    def __getattr__(self, name: str) -> object:
        # ``attrs``, ``store`` and identity fields are the parent's own.
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._parent, name)

    def group_keys(self) -> List[str]:
        return [name for name in _group_names(self._parent) if name not in self._hidden]

    def keys(self) -> List[str]:
        return self.group_keys()

    def __contains__(self, key: object) -> bool:
        return key not in self._hidden and key in self._parent  # type: ignore[operator]

    def __getitem__(self, key: str) -> object:
        if key in self._hidden:
            raise KeyError(key)
        return self._parent[key]  # type: ignore[index]

    def get(self, key: str, default: object = None) -> object:
        if key in self._hidden:
            return default
        value = self._parent.get(key)  # type: ignore[attr-defined]
        return default if value is None else value


def refined_subject_mask_runs_without_worker_drafts(
    parent: object,
) -> Tuple[object, Tuple[str, ...]]:
    """Return ``parent`` with worker drafts hidden, and the hidden names.

    A parent without worker drafts is returned as the same object, so stores
    that predate the bundle pipeline are resolved exactly as before.
    """

    drafts: List[str] = []
    for name in _group_names(parent):
        child = _child(parent, name)
        if child is not None and is_refined_subject_mask_worker_draft(child):
            drafts.append(name)
    if not drafts:
        return parent, ()
    return _RunsParentView(parent, frozenset(drafts)), tuple(drafts)


@dataclass(frozen=True)
class RefinedSubjectMaskSelection:
    """One refined subject-mask selection in the reconciler's vocabulary."""

    run_name: Optional[str]
    group: Optional[object]
    selector: str
    latest_run: Optional[str] = None
    latest_source_run: Optional[str] = None
    reason: Optional[str] = None
    details: Dict[str, object] = field(default_factory=dict)

    def as_source_run_resolution(self) -> SourceRunResolution:
        return (
            self.run_name,
            self.group,
            self.selector,
            self.latest_run,
            self.latest_source_run,
        )


def _manifest_payload_digest(group: object) -> Optional[object]:
    attrs = _attrs(group)
    manifest = (
        attrs.get(SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE)
        if attrs is not None
        else None
    )
    return manifest.get("payload_digest") if isinstance(manifest, Mapping) else None


def _bundle_candidate(
    root: object,
    *,
    bundle_parent: object,
    bundle_id: str,
    refined_parent: object,
    subject_masks_run: str,
    subject_masks_group: object,
) -> Dict[str, object]:
    """Classify one bundle against the selected raw run.

    ``state`` is ``usable`` only for a complete bundle with an owner-valid
    manifest of this recording whose raw member is the selected run and whose
    raw and refined members are the complete runs the manifest sealed.
    """

    candidate: Dict[str, object] = {"bundle_id": bundle_id}
    try:
        return _classify_bundle(
            candidate,
            root,
            bundle_parent=bundle_parent,
            refined_parent=refined_parent,
            subject_masks_run=subject_masks_run,
            subject_masks_group=subject_masks_group,
        )
    except Exception:
        # An unreadable bundle is never usable; it must not fail the dataset.
        candidate["state"] = "unreadable"
        return candidate


def _classify_bundle(
    candidate: Dict[str, object],
    root: object,
    *,
    bundle_parent: object,
    refined_parent: object,
    subject_masks_run: str,
    subject_masks_group: object,
) -> Dict[str, object]:
    bundle_id = str(candidate["bundle_id"])
    bundle = _child(bundle_parent, bundle_id)
    attrs = _attrs(bundle) if bundle is not None else None
    manifest = (
        attrs.get(SUBJECT_MASK_BUNDLE_MANIFEST_ATTRIBUTE) if attrs is not None else None
    )
    if not isinstance(manifest, Mapping) or validate_subject_mask_bundle_manifest(
        manifest
    ):
        candidate["state"] = "manifest_invalid"
        return candidate
    payload = manifest["payload"]
    members = payload["members"]
    raw_run = str(members["raw"]["run_id"])
    refined_run = str(members["refined"]["run_id"])
    candidate.update(
        {
            "raw_run": raw_run,
            "refined_run": refined_run,
            "manifest_digest": manifest.get("payload_digest"),
        }
    )
    if raw_run != subject_masks_run:
        candidate["state"] = "other_raw_run"
        return candidate
    refined = _child(refined_parent, refined_run)
    root_attrs = _attrs(root) or {}
    if not is_run_complete_in_parent(bundle_parent, bundle):
        state = "incomplete"
    elif attrs.get("stage_selector_eligible") is not False:  # type: ignore[union-attr]
        state = "individually_selector_eligible"
    elif payload.get("recording_identity") != root_attrs.get("recording_id"):
        state = "recording_identity_mismatch"
    elif _manifest_payload_digest(subject_masks_group) != members["raw"].get(
        "manifest_payload_digest"
    ):
        state = "raw_member_changed"
    elif refined is None:
        state = "refined_member_missing"
    elif is_refined_subject_mask_worker_draft(refined):
        state = "refined_member_is_worker_draft"
    elif not is_run_complete_in_parent(refined_parent, refined):
        state = "refined_member_incomplete"
    elif _manifest_payload_digest(refined) != members["refined"].get(
        "manifest_payload_digest"
    ):
        state = "refined_member_changed"
    else:
        state = "usable"
    candidate["state"] = state
    return candidate


def _public_candidates(candidates: List[Dict[str, object]]) -> List[Dict[str, object]]:
    return [
        {key: value for key, value in candidate.items() if key != "manifest_digest"}
        for candidate in candidates
    ]


def _resolve_bundle_member(
    root: object,
    *,
    refined_parent: object,
    subject_masks_run: Optional[str],
    subject_masks_group: object,
    ignored_drafts: Tuple[str, ...],
) -> Optional[RefinedSubjectMaskSelection]:
    """Select the refined member of the bundle that binds the selected raw run.

    Returns ``None`` when the store has no bundle to consider.
    """

    if refined_parent is None or not subject_masks_run or subject_masks_group is None:
        return None
    try:
        bundle_parent = root.get(SUBJECT_MASK_BUNDLE_FAMILY)  # type: ignore[attr-defined]
    except Exception:
        bundle_parent = None
    bundle_ids = _group_names(bundle_parent)
    if not bundle_ids:
        return None
    candidates = [
        _bundle_candidate(
            root,
            bundle_parent=bundle_parent,
            bundle_id=bundle_id,
            refined_parent=refined_parent,
            subject_masks_run=subject_masks_run,
            subject_masks_group=subject_masks_group,
        )
        for bundle_id in bundle_ids
    ]
    details: Dict[str, object] = {}
    if ignored_drafts:
        details["ignored_worker_draft_runs"] = list(ignored_drafts)

    def refused(
        selector: str, reason: str, shown: Optional[Dict[str, object]]
    ) -> RefinedSubjectMaskSelection:
        return RefinedSubjectMaskSelection(
            run_name=None,
            group=None,
            selector=selector,
            latest_run=(
                str(shown["refined_run"]) if shown and "refined_run" in shown else None
            ),
            latest_source_run=(
                str(shown["raw_run"]) if shown and "raw_run" in shown else None
            ),
            reason=reason,
            details={
                **details,
                "subject_mask_bundle_candidates": _public_candidates(candidates),
            },
        )

    usable = [c for c in candidates if c["state"] == "usable"]
    if usable:
        root_attrs = _attrs(root) or {}
        if SUBJECT_MASK_BUNDLE_AUTHORITY_ATTR in root_attrs:
            details["root_subject_mask_authority_present"] = True
            return refused(
                SELECTOR_AUTHORITY_UNRESOLVED,
                "subject_mask_authority_unresolved",
                usable[-1],
            )
        refined_runs = sorted({str(c["refined_run"]) for c in usable})
        if len(refined_runs) != 1:
            return refused(
                SELECTOR_BUNDLE_AMBIGUOUS,
                "ambiguous_subject_mask_bundle_members",
                None,
            )
        refined_run = refined_runs[0]
        if len(usable) == 1:
            details["subject_mask_bundle_id"] = usable[0]["bundle_id"]
            details["subject_mask_bundle_manifest_digest"] = usable[0][
                "manifest_digest"
            ]
        else:
            details["subject_mask_bundle_ids"] = [c["bundle_id"] for c in usable]
        details.update(
            {
                "source_subject_mask_run": subject_masks_run,
                "source_subject_mask_binding": SUBJECT_MASK_BUNDLE_BINDING,
                ACTIVATION_STATE_KEY: ACTIVATION_STATE_NOT_ACTIVATED,
            }
        )
        return RefinedSubjectMaskSelection(
            run_name=refined_run,
            group=_child(refined_parent, refined_run),
            selector=SELECTOR_BUNDLE_MEMBER_INACTIVE,
            details=details,
        )

    bound_to_selected = [
        c for c in candidates if c["state"] not in {"manifest_invalid", "other_raw_run"}
    ]
    if bound_to_selected:
        shown = bound_to_selected[-1]
        return refused(
            SELECTOR_BUNDLE_UNUSABLE, f"subject_mask_bundle_{shown['state']}", shown
        )
    other_raw = [c for c in candidates if c["state"] == "other_raw_run"]
    if other_raw:
        return refused(
            SELECTOR_BUNDLE_SOURCE_MISMATCH,
            "stale_vs_latest_subject_masks",
            other_raw[-1],
        )
    return refused(
        SELECTOR_BUNDLE_UNUSABLE, "subject_mask_bundle_manifest_invalid", None
    )


def resolve_refined_subject_masks(
    root: object,
    *,
    refined_parent: object,
    subject_masks_run: Optional[str],
    subject_masks_group: object,
    resolve_by_flat_source_attr: Callable[[object], SourceRunResolution],
) -> RefinedSubjectMaskSelection:
    """Resolve the refined subject-mask run for the selected raw run.

    Worker drafts are never candidates.  A run that the historical flat
    ``source_subject_mask_run`` resolver matches is returned exactly as
    before, so a family's explicit selection is not displaced by a bundle
    that was never activated.  Otherwise the refined member of a complete
    bundle that binds the selected raw run is selected.  When neither route
    yields a run, a bundle diagnosis replaces a flat result that has nothing
    to say about the published run.
    """

    visible_parent, ignored_drafts = refined_subject_mask_runs_without_worker_drafts(
        refined_parent
    )
    flat = RefinedSubjectMaskSelection(*resolve_by_flat_source_attr(visible_parent))
    if flat.group is not None:
        return flat
    bundle = _resolve_bundle_member(
        root,
        refined_parent=refined_parent,
        subject_masks_run=subject_masks_run,
        subject_masks_group=subject_masks_group,
        ignored_drafts=ignored_drafts,
    )
    if bundle is None:
        return flat
    if bundle.group is not None or flat.selector in _UNINFORMATIVE_FLAT_SELECTORS:
        return bundle
    return flat


__all__ = [
    "RefinedSubjectMaskSelection",
    "describe_refined_keypoint_snapshot_selection",
    "is_refined_subject_mask_worker_draft",
    "refined_keypoint_snapshot_source_run",
    "refined_subject_mask_runs_without_worker_drafts",
    "resolve_refined_subject_masks",
]
