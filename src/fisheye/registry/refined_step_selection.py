"""Run selection for the mask, refined keypoint and eye-angle step rows.

``recording_step_status`` is technical stage evidence: it says that a complete
run bound to the selected upstream run exists.  It does not say that the run
was reviewed or accepted.  The helpers here let reconciliation recognise runs
whose selection or upstream binding is recorded by the current publication
contracts instead of family selectors and flat ``source_*_run`` attributes:

* an immutable refined-keypoint snapshot binds its raw keypoint run in
  ``source_bindings`` (owner: ``shared.zarr.refined_keypoint_manifest``);
* a published refined subject-mask core carries no flat source attribute; its
  raw run is bound by the recording-level bundle manifest (owner:
  ``shared.zarr.subject_mask_bundle_publication``);
* an activated bundle is selected by the root ``subject_mask_authority``
  envelope, resolved by that owner's open-root resolver.  When the envelope
  is present the raw mask row selects its raw member and the bundle route
  selects its refined member; an envelope that does not validate is reported
  on both rows and no run is chosen in its place;
* a keypoint coordinate successor records the raw keypoint run it republishes
  and the bundle authority it was sealed under in its lineage record (owner:
  ``shared.zarr.coordinate_successor_authority``).

Only already-open group objects and their attributes are read; no array is
read and no archive path is reopened.  The path-based admissions (sealed
member receipts, direct/consolidated declarations) stay with the consumers
that read member arrays.

Stores without a root ``subject_mask_authority`` are resolved exactly as
before, as are runs that the historical flat attributes already match.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Optional, Tuple

from fisheye.shared.zarr.coordinate_successor_authority import (
    COORDINATE_SUCCESSOR_AUTHORITY_ATTR,
    KEYPOINT_COORDINATE_SUCCESSOR_KIND,
    load_coordinate_successor_authority,
)
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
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
    resolve_active_subject_mask_bundle_from_root,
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
SELECTOR_SUBJECT_MASK_AUTHORITY = "subject_mask_authority"
REASON_AUTHORITY_UNRESOLVED = "subject_mask_authority_unresolved"
AUTHORITY_PRESENT_KEY = "root_subject_mask_authority_present"
AUTHORITY_ERRORS_KEY = "subject_mask_authority_errors"

# Detail keys and values of the eye-angle source freshness route.
KEYPOINT_SUCCESSOR_BINDING = "keypoint_coordinate_successor"
ACCEPTED_DERIVED_SOURCE_REFS_KEY = "accepted_derived_source_refs"
DERIVED_SOURCE_REF_REFUSALS_KEY = "derived_source_ref_refusals"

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
LatestRunResolution = Tuple[Optional[str], Optional[object], str]
DerivedSourceAcceptor = Callable[[str, str, Dict[str, object]], bool]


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
class SubjectMaskAuthoritySelection:
    """The root ``subject_mask_authority`` as the mask step rows read it.

    ``present`` is false for a store without the envelope, whose rows are
    resolved by the routes that predate it.  A present envelope either
    validated (``errors`` empty) and names the raw and refined members, or
    carries the owner's reason and selects nothing.
    """

    present: bool = False
    errors: Tuple[str, ...] = ()
    bundle_id: Optional[str] = None
    bundle_manifest_digest: Optional[str] = None
    generation: Optional[int] = None
    raw_run: Optional[str] = None
    raw_group: Optional[object] = None
    refined_run: Optional[str] = None

    @property
    def valid(self) -> bool:
        return self.present and not self.errors

    @property
    def raw_selection(self) -> Optional[LatestRunResolution]:
        """The raw mask row's selection, or ``None`` without an envelope."""

        if not self.present:
            return None
        if self.errors:
            return None, None, SELECTOR_AUTHORITY_UNRESOLVED
        return self.raw_run, self.raw_group, SELECTOR_SUBJECT_MASK_AUTHORITY

    @property
    def refusal_reason(self) -> Optional[str]:
        return REASON_AUTHORITY_UNRESOLVED if self.present and self.errors else None

    @property
    def details(self) -> Dict[str, object]:
        if not self.present:
            return {}
        if self.errors:
            return {
                AUTHORITY_PRESENT_KEY: True,
                AUTHORITY_ERRORS_KEY: list(self.errors),
            }
        return {
            "subject_mask_authority_generation": self.generation,
            "subject_mask_bundle_id": self.bundle_id,
            "subject_mask_bundle_manifest_digest": self.bundle_manifest_digest,
        }


def resolve_subject_mask_authority(root: object) -> SubjectMaskAuthoritySelection:
    """Read the root ``subject_mask_authority`` through its owner's resolver.

    The owner validates the envelope, its bundle manifest and the member
    manifests on the open root.  The raw member must also be complete in its
    family, as every other selected run is.  A failure never fails the
    dataset and never falls back to another run: it is kept as ``errors``.
    """

    root_attrs = _attrs(root) or {}
    if SUBJECT_MASK_BUNDLE_AUTHORITY_ATTR not in root_attrs:
        return SubjectMaskAuthoritySelection()
    try:
        active = resolve_active_subject_mask_bundle_from_root(root)
        if active is None:
            raise ValueError("Subject-mask bundle authority is null.")
        raw = active["members"]["raw"]
        if not is_run_complete_in_parent(
            _child(root, str(raw["run_path"]).split("/", 1)[0]), raw["group"]
        ):
            raise ValueError(
                "Active subject-mask bundle raw member is not complete in its family."
            )
        return SubjectMaskAuthoritySelection(
            present=True,
            bundle_id=str(active["bundle_id"]),
            bundle_manifest_digest=str(active["bundle_manifest_digest"]),
            generation=int(active["generation"]),
            raw_run=str(raw["run_id"]),
            raw_group=raw["group"],
            refined_run=str(active["members"]["refined"]["run_id"]),
        )
    except Exception as exc:
        return SubjectMaskAuthoritySelection(
            present=True, errors=(f"{type(exc).__name__}: {exc}",)
        )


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
    authority: Optional[SubjectMaskAuthoritySelection] = None,
) -> Optional[RefinedSubjectMaskSelection]:
    """Select the refined member of the bundle that binds the selected raw run.

    With a validated root authority only that authority's bundle is
    considered.  Returns ``None`` when the store has no bundle to consider.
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

    if (
        authority is not None
        and authority.valid
        and authority.raw_run == subject_masks_run
    ):
        active = next(
            (c for c in candidates if c["bundle_id"] == authority.bundle_id), None
        )
        if (
            active is not None
            and active["state"] == "usable"
            and active["manifest_digest"] == authority.bundle_manifest_digest
            and active["refined_run"] == authority.refined_run
        ):
            refined_run = str(active["refined_run"])
            details.update(
                {
                    **authority.details,
                    "source_subject_mask_run": subject_masks_run,
                    "source_subject_mask_binding": SUBJECT_MASK_BUNDLE_BINDING,
                }
            )
            return RefinedSubjectMaskSelection(
                run_name=refined_run,
                group=_child(refined_parent, refined_run),
                selector=SELECTOR_SUBJECT_MASK_AUTHORITY,
                details=details,
            )
        details[AUTHORITY_PRESENT_KEY] = True
        if (
            active is not None
            and "refined_run" in active
            and active["state"] != "usable"
        ):
            return refused(
                SELECTOR_BUNDLE_UNUSABLE,
                f"subject_mask_bundle_{active['state']}",
                active,
            )
        return refused(
            SELECTOR_AUTHORITY_UNRESOLVED, REASON_AUTHORITY_UNRESOLVED, active
        )

    usable = [c for c in candidates if c["state"] == "usable"]
    if usable:
        root_attrs = _attrs(root) or {}
        if SUBJECT_MASK_BUNDLE_AUTHORITY_ATTR in root_attrs:
            # Reached only by a caller that did not resolve the authority.
            details[AUTHORITY_PRESENT_KEY] = True
            return refused(
                SELECTOR_AUTHORITY_UNRESOLVED,
                REASON_AUTHORITY_UNRESOLVED,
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
    authority: Optional[SubjectMaskAuthoritySelection] = None,
) -> RefinedSubjectMaskSelection:
    """Resolve the refined subject-mask run for the selected raw run.

    Worker drafts are never candidates.  A run that the historical flat
    ``source_subject_mask_run`` resolver matches is returned exactly as
    before, so a family's explicit selection is not displaced by a bundle
    that was never activated.  Otherwise the refined member of a complete
    bundle that binds the selected raw run is selected: the root authority's
    bundle when ``authority`` validated, else the one never-activated bundle.
    When neither route yields a run, a bundle diagnosis replaces a flat result
    that has nothing to say about the published run.

    A root authority that is present but did not validate selected no raw
    run; no refined run is chosen either and the owner's reason is reported.
    """

    if authority is not None and authority.present and not authority.valid:
        return RefinedSubjectMaskSelection(
            run_name=None,
            group=None,
            selector=SELECTOR_AUTHORITY_UNRESOLVED,
            reason=REASON_AUTHORITY_UNRESOLVED,
            details=authority.details,
        )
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
        authority=authority,
    )
    if bundle is None:
        return flat
    if bundle.group is not None or flat.selector in _UNINFORMATIVE_FLAT_SELECTORS:
        return bundle
    return flat


def _keypoint_successor_binding(
    root: object,
    *,
    source_run: str,
    selected_raw_run: Optional[str],
    active_keypoint_bundle: Optional[Mapping[str, object]],
) -> Tuple[Optional[Dict[str, object]], Optional[str]]:
    """Bind a keypoint coordinate successor to the selected keypoints.

    Returns ``(evidence, refusal)``.  Both are ``None`` for a run that carries
    no successor lineage record: such a run is not a successor, whatever its
    name.  Otherwise the record must pass its owner's loader, and it must
    name the selected raw keypoint run as its source and be sealed under the
    keypoint bundle authority that is active now, with that authority's raw
    member digests.  Only attributes are read.
    """

    parent = _child(root, "keypoints_runs")
    run = _child(parent, source_run) if parent is not None else None
    attrs = _attrs(run) if run is not None else None
    try:
        claimed = attrs is not None and COORDINATE_SUCCESSOR_AUTHORITY_ATTR in attrs
    except Exception:
        claimed = False
    if not claimed:
        return None, None
    run_path = f"keypoints_runs/{source_run}"
    try:
        document = load_coordinate_successor_authority(
            run,
            expected_kind=KEYPOINT_COORDINATE_SUCCESSOR_KIND,
            expected_successor_run_path=run_path,
        )
    except Exception as exc:
        return None, f"successor_lineage_record_invalid: {exc}"
    try:
        complete = is_run_complete_in_parent(parent, run)
    except Exception:
        complete = False
    if not complete:
        return None, "successor_run_incomplete"
    source = document["payload"]["source"]
    sealed = document["payload"]["source_authority"]
    if (
        not selected_raw_run
        or source.get("run_path") != f"keypoints_runs/{selected_raw_run}"
    ):
        return None, "successor_source_is_not_the_selected_raw_keypoint_run"
    active = (
        active_keypoint_bundle.get("authority")
        if isinstance(active_keypoint_bundle, Mapping)
        else None
    )
    if (
        not isinstance(active, Mapping)
        or dict(active) != sealed.get("record")
        or canonical_json_sha256(dict(active)) != sealed.get("record_sha256")
    ):
        return None, "successor_sealed_under_another_keypoint_bundle_authority"
    members = active.get("members")
    raw_member = members.get("raw_keypoints") if isinstance(members, Mapping) else None
    if not isinstance(raw_member, Mapping) or any(
        source.get(name) != raw_member.get(name)
        for name in (
            "run_path",
            "manifest_payload_digest",
            "manifest_document_digest",
            "logical_content_digest",
        )
        if name == "run_path" or name in raw_member
    ):
        return None, "successor_source_differs_from_the_active_raw_keypoint_member"
    return {
        "binding": KEYPOINT_SUCCESSOR_BINDING,
        "run_path": run_path,
        "derived_from_run_path": source["run_path"],
        "coordinate_successor_authority_digest": canonical_json_sha256(document),
        "keypoint_bundle_authority_digest": sealed["record_sha256"],
        "keypoint_bundle_authority_generation": active.get("generation"),
    }, None


def keypoint_coordinate_successor_acceptor(
    root: object,
    selected_raw_run: Optional[str],
    active_keypoint_bundle: Optional[Mapping[str, object]],
) -> DerivedSourceAcceptor:
    """Freshness acceptor for a run whose keypoint source is a successor.

    The eye-angle method reads the coordinate successor of the raw keypoint
    run, not the refined run the step row expects.  The returned callable
    takes the source attribute name, the run it names and a details sink; it
    returns true, recording the evidence, when that run is a validated
    successor of the selected keypoints.  A successor that is refused is
    recorded with its reason and stays a mismatch; a run that is not a
    successor leaves the sink untouched.
    """

    cache: Dict[str, Tuple[Optional[Dict[str, object]], Optional[str]]] = {}

    def accept(attr: str, actual: str, sink: Dict[str, object]) -> bool:
        if actual not in cache:
            cache[actual] = _keypoint_successor_binding(
                root,
                source_run=actual,
                selected_raw_run=selected_raw_run,
                active_keypoint_bundle=active_keypoint_bundle,
            )
        evidence, refusal = cache[actual]
        if evidence is not None:
            accepted = sink.setdefault(ACCEPTED_DERIVED_SOURCE_REFS_KEY, {})
            accepted[attr] = dict(evidence)  # type: ignore[index]
            return True
        if refusal is not None:
            refusals = sink.setdefault(DERIVED_SOURCE_REF_REFUSALS_KEY, [])
            refusals.append(  # type: ignore[attr-defined]
                {
                    "attr": attr,
                    "actual": actual,
                    "binding": KEYPOINT_SUCCESSOR_BINDING,
                    "reason": refusal,
                }
            )
        return False

    return accept


__all__ = [
    "DerivedSourceAcceptor",
    "RefinedSubjectMaskSelection",
    "SubjectMaskAuthoritySelection",
    "describe_refined_keypoint_snapshot_selection",
    "is_refined_subject_mask_worker_draft",
    "keypoint_coordinate_successor_acceptor",
    "refined_keypoint_snapshot_source_run",
    "refined_subject_mask_runs_without_worker_drafts",
    "resolve_refined_subject_masks",
    "resolve_subject_mask_authority",
]
