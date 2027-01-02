"""Publish a standalone quality run for one named, already-published refined member.

An existing recording's analysis Zarr already holds published refined
subject-mask members.  This driver computes a mask-quality run for exactly one
of them, named by the operator, under a named registered quality recipe.  It
re-finalizes nothing, and computing a run never writes into the recording
(only ``import --apply`` does, below, also as a step of ``materialize
--apply``): the recording is opened read-only, and
the run is written by the existing inline publisher
(:func:`publish_selector_ineligible_subject_mask_quality_snapshot`) as a sealed,
manifest-validated, selector-ineligible standalone store below an explicit
output root that must pass the existing shadow-destination guard::

    <output-root>/<output-run>.zarr/subject_mask_quality_runs/<output-run>

Verbs:

``plan``
    Read-only; creates nothing.  Resolves and validates the named refined
    member and its run manifest, builds the source expectation, and reports
    the rows, shapes, decoded read volume, recipe, policy digest and
    destination.  It refuses every condition ``apply`` would refuse.
``apply``
    Runs ``plan``, then the existing publisher in inline mode with the
    recipe's default policy, then reads the sealed run back for summary counts.
    The store is created exclusively, so a failed or interrupted apply cannot
    be retried under the same ``--output-run``: the partial store stays (it
    never validates) and ``plan``/``apply`` refuse the existing destination.
    Retry with a new ``--output-run``, or remove the failed store by hand
    after inspecting it.
``validate``
    Opens the sealed run read-only, validates it with the existing quality
    publication validator against the refined member's manifest in the
    recording, checks its producing-code binding, and reports the same
    summary counts.  Without ``--output-root`` it validates the run imported
    into the recording (``subject_mask_quality_runs/<output-run>``) through
    the recording's consolidated metadata.
``import``
    Read-only by default: runs ``validate`` on the standalone run and refuses
    a run name already present in the recording (on disk, in direct or in
    consolidated metadata), then reports what ``--apply`` would write.  With
    ``--apply`` it publishes the run group (only) into the recording as the
    named, selector-ineligible candidate
    ``subject_mask_quality_runs/<output-run>`` through the shared atomic run
    publisher (recording publication lock, SHA-256-verified hidden copy,
    atomic rename), consolidates the recording root as the final visibility
    step and validates the run in place in both metadata views.  The
    standalone store's root and family labels are not copied; no selector,
    ``latest``, ``authoritative_run``, root ``subject_mask_authority`` or
    bundle is created or changed.  A failure before the rename leaves the
    recording unchanged and may be retried; a failure after it leaves a
    failed, selector-ineligible tombstone at the name, which is then spent.
``materialize``
    One job per input, sequencing the verbs above with the standalone store
    as its intermediate, so that a failed or invalid run never reaches the
    recording.  ``--staging-root`` takes the role ``--output-root`` has for
    ``apply``.  Read-only by default: runs ``plan`` and every refusal the
    later steps would raise that is known now (a run name already present in
    the recording, an existing staging destination) and creates nothing in
    the recording or the staging root; ``--write-admission-receipt`` also
    writes a create-only JSON receipt binding the plan (outside the
    recording and every Zarr store).  With ``--apply`` it runs ``plan``,
    ``apply`` into ``<staging-root>/<output-run>.zarr``, ``validate`` of that
    standalone run, ``import --apply`` and ``validate`` in the recording,
    stopping at the first failure; ``--admission-receipt`` refuses unless a
    fresh plan equals every bound field.  The final in-recording validation
    runs inside the import's guarded flow (publication lock held, after the
    root consolidation and the import's own validation in both views), so a
    failure there tombstones the run exactly like a failure inside the
    import.  A refusal (exit 2) is reported only at ``plan``, when nothing
    was computed or written; every later failure is ``failed`` (exit 1).  A
    refusal or failure reports ``failed_step``, ``recording_state``,
    ``run_name_in_recording``, ``recording_tombstone`` (found by inspecting
    the recording after the failure; a run at the name is this job's only if
    its manifest payload digest equals the one this job's own compute step
    sealed, never one read back from a staging store) and
    ``staging_store_exists``.

    Outcomes of materialize, one per line:
    exit / status / failed_step / recording_state / run_name_in_recording /
    staging_store_exists / recording_tombstone -> what the runner should do.
    (2 / refused happens only with failed_step plan, for a refusal; every
    other failure is 1 / failed.)

      0 / imported / - / - / - / - / -
          -> done; the run is in the recording (--apply).
      0 / planned / - / - / - / - / -
          -> read-only form passed; nothing was written.
      2 / refused / plan / unchanged / false / false|true / null
          -> fix the input; the name is free in the recording (true: the
             staging destination exists; use a fresh --staging-root).
      2 / refused / plan / run_name_already_present / true / false|true / null
          -> use a new name (or run validate if this may be your own earlier
             success; see below).
      1 / failed / plan / unchanged / false / false|true / null
          -> an error, not a refusal, while planning (e.g. an I/O error);
             nothing was computed or written; same name (true: use a fresh
             --staging-root).
      1 / failed / plan / run_name_already_present / true / false|true / null
          -> an error while planning; the name was already present; use a
             new name.
      2|1 / refused|failed / any / unknown / null / false|true / null
          -> inspect the recording by hand.
      1 / failed / compute|validate_standalone / unchanged / false / true / null
          -> same name, fresh --staging-root.
      1 / failed / compute / unchanged / false / false / null
          -> failed before the staging store was created; same name, and the
             same --staging-root may be reused.
      1 / failed / import / unchanged / false / true / null
          -> failed before the rename; same name, fresh --staging-root.
      1 / failed / import / run_name_spent / true / true /
          import_failed_publication
          -> tombstoned by the import; use a new name.
      1 / failed / validate_in_recording / run_name_spent / true / true /
          final_validation_failed
          -> the final validation failed inside the import's guarded flow and
             the run was tombstoned; use a new name.
      1 / failed / import / run_published / true / true / null
          -> this job's run is in the recording and valid (the import's last
             byte check after the publisher returned failed); do not
             recompute.
      2|1 / refused|failed / any / run_name_taken_by_another_writer / true /
          true|false / null
          -> another writer published this name during the job; use a new
             name; this job's result is only in its staging store.
      no report (killed by a signal, BaseException)
          -> inspect the recording by hand or with validate.
      2 / no report: argparse usage text on stderr, no JSON
          -> the command line is invalid; nothing was read or written; fix
             it.  Only the missing JSON report tells it from a refusal.

    Notes for a runner:

    - A retry needs a fresh ``--staging-root`` per attempt: the staging
      destination is created exclusively.  ``unchanged`` means the name is
      free in the recording; ``staging_store_exists`` true means the same
      name is unusable under that staging root.
    - Re-running a job that already succeeded yields
      ``run_name_already_present`` (exit 2 at ``plan``).  A runner that lost
      the acknowledgement cannot tell its own earlier success from a foreign
      run from this report alone; it must run ``validate`` on the
      in-recording run or keep its own record.
    - A job killed by a signal, or stopped by a BaseException, prints no
      report: inspect the recording by hand or with ``validate``.  Two
      windows exist, as in ``import --apply``: a kill after the rename
      leaves a run directory marked complete but absent from consolidated
      metadata until the next root consolidation; a kill during the copy
      leaves a hidden ``.<run>.publish_tmp...`` directory beside the run.
    - ``run_name_taken_by_another_writer`` at ``compute`` means this job
      sealed nothing of its own: a staging store at the destination is the
      other job's (a shared ``--staging-root``), not this job's result.
    - Validation checks integrity and bindings, not the scientific result;
      the admission receipt is not recorded in the run.
    - The staging store is never deleted, on success or failure: it is the
      evidence of what was computed (a node-local staging root disappears
      with the job).

Every run records its producing code and environment as the run group's
``run_provenance`` attribute (``palette.run_provenance.v1``: commit, dirty
flag, code-identity source, the environment summary and identity, inputs and
parameters).  It is written in the same write that declares the run, so the
sealed manifest's ``metadata_declarations_digest`` binds it; ``validate``
refuses a run without it.  ``plan`` and ``apply`` refuse a dirty tree unless
``--allow-dirty-producer`` is given (tests and development only; recorded).

The refined member is named explicitly and is never resolved through a
selector or authority: it may be any validated published refined member,
including one that is not the recording's active subject-mask authority.
Recipes that need inputs beyond the stored refined masks (the raw-agreement
recipe needs the raw member's probabilities) are refused; they need the
raw-bound publication path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import zarr

from fisheye.shared import system_metadata
from fisheye.shared.atomic_run_publisher import (
    ATOMIC_PUBLICATION_OWNER_ATTR,
    ATOMIC_PUBLICATION_TOMBSTONE_ATTR,
    AtomicRunPublishSpec,
    atomic_publish_run_group,
    tree_inventory,
)
from fisheye.shared.json_safety import write_json_atomic
from fisheye.shared.run_provenance import (
    PRODUCING_CODE_GIT_TIMEOUT_SECONDS as _SHARED_PRODUCING_CODE_GIT_TIMEOUT_SECONDS,
    RUN_PROVENANCE_ATTR,
    build_writer_run_provenance,
    describe_unknown_git_identity,
    git_identity,
    known_commit_and_dirty,
    validate_run_provenance,
)
from fisheye.shared.subject_mask_worker_pool import (
    cap_subject_mask_driver_opencv_threads,
)
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.zarr.metadata_equivalence import (
    validate_direct_consolidated_subtree,
)
from fisheye.shared.zarr.subject_mask_core_publication import (
    SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE,
    validate_persisted_subject_mask_core_publication,
)
from fisheye.shared.zarr.subject_mask_final_layout_units import (
    SUBJECT_MASK_COMPOSABLE_LOGICAL_IDENTITY_ALGORITHM,
)
from fisheye.shared.zarr.subject_mask_quality_manifest import (
    SUBJECT_MASK_QUALITY_RUN_MANIFEST_ATTRIBUTE,
    validate_subject_mask_quality_publication,
)
from fisheye.shared.zarr.subject_mask_quality_publication import (
    DEFAULT_SOURCE_COMPUTE_BLOCK_BYTES,
    DEFAULT_SUBJECT_MASK_QUALITY_SHADOW_ROOT,
    SubjectMaskQualityComposableSourceExpectation,
    publish_selector_ineligible_subject_mask_quality_snapshot,
    require_local_subject_mask_quality_scratch_root,
    require_safe_subject_mask_quality_shadow_destination,
    subject_mask_quality_metadata_declaration_maps,
)
from fisheye.shared.zarr.subject_mask_quality_recipes import (
    SubjectMaskQualityRecipe,
    resolve_subject_mask_quality_recipe,
    subject_mask_quality_recipe_by_name,
    subject_mask_quality_recipe_names,
)
from fisheye.shared.zarr.subject_mask_quality_schema import (
    SUBJECT_MASK_QUALITY_SCHEMA_V1,
    SubjectMaskQualityDimensions,
    SubjectMaskQualitySourceReference,
)
from fisheye.shared.zarr.subject_mask_quality_storage import (
    plan_subject_mask_quality_storage,
)
from fisheye.shared.zarr.subject_mask_schema import (
    SubjectMaskComponentRegistry,
    SubjectMaskDimensions,
)
from fisheye.shared.zarr_helpers import (
    archive_metadata_publication_lock,
    archive_metadata_publication_lock_path,
    consolidate_metadata_capture_expected_warnings,
)
from fisheye.shared.zarr_io import open_zarr_root
from fisheye.shared.zarr_run_completion import (
    COMPLETION_EPOCH_ATTR,
    COMPLETION_EPOCH_STRICT,
    PALETTE_STORE_EPOCH_ATTR,
    RUN_COMPLETION_CONTRACT,
    RUN_COMPLETION_CONTRACT_ATTR,
    RUN_COMPLETION_STATUS_ATTR,
    RUN_STATUS_COMPLETE,
    require_runs_parent,
)

REPORT_SCHEMA_ID = "palette.subject_mask_quality.refined_member_driver_report"
REPORT_SCHEMA_VERSION = 1
CREATED_BY = "publish_refined_member_quality"
IMPORT_PUBLISH_SCHEMA_ID = "palette.subject_mask_quality.refined_member_import.v1"
_IMPORT_LOCK_SUFFIX = "subject-mask-quality-import"
# Bound on each git call that reads the producing-code identity (the shared
# run_provenance bound): the default 2 s is too short for a first
# ``git status`` on a cold /groups worktree, and the driver refuses without a
# known identity.
PRODUCING_CODE_GIT_TIMEOUT_SECONDS = _SHARED_PRODUCING_CODE_GIT_TIMEOUT_SECONDS
REFINED_FAMILY = "refined_subject_masks_runs"
QUALITY_FAMILY = "subject_mask_quality_runs"
QUALITY_SOURCE_PATHS = (
    "masks_roi",
    "instance_key",
    "source_crop_row_ids",
    "source_acquisition_frame_index",
    "frame_row_offsets",
    "available_channels",
)
EYE_COMPONENTS = ("eye_left", "eye_right")
# Words that select or resolve a run instead of naming one.  The operator must
# name the exact member (and the exact output run), never a selector.
SELECTOR_WORDS = frozenset(
    {
        "active",
        "auto",
        "authoritative",
        "authoritative_run",
        "authority",
        "current",
        "default",
        "latest",
        "latest_complete",
        "latest_pending",
        "none",
        "null",
        "selected",
    }
)
_SELECTOR_ATTRIBUTES = (
    "latest",
    "latest_complete",
    "latest_pending",
    "authoritative_run",
)
_SUMMARY_BLOCK_ROWS = 1 << 20
# Store-name suffixes recording discovery treats as recording stores
# (``*_analysis.zarr``, ``*_training.zarr``).
RESERVED_STORE_SUFFIXES = ("_analysis", "_training")


class RefinedMemberQualityRefusal(ValueError):
    """A condition under which the driver refuses before creating anything."""


@dataclass(frozen=True)
class RefinedMemberQualityPlan:
    recording: Path
    refined_run: str
    source_manifest: Mapping[str, Any]
    source: (
        SubjectMaskQualitySourceReference
        | SubjectMaskQualityComposableSourceExpectation
    )
    components: SubjectMaskComponentRegistry
    dimensions: SubjectMaskDimensions
    source_shapes: Mapping[str, Mapping[str, Any]]
    recipe: SubjectMaskQualityRecipe
    policy: Any
    output_root: Path
    destination: Path
    output_run: str
    scratch_root: Path
    compute_workers: int
    source_compute_block_bytes: int
    scratch_bytes_estimate: int
    member_bounded_validation_rows: Mapping[str, list[list[int]]]
    active_authority_refined_run: str | None
    producing_commit: str
    producing_commit_dirty: bool
    code_identity_source: str | None
    allow_dirty_producer: bool

    @property
    def refined_run_path(self) -> str:
        return f"{REFINED_FAMILY}/{self.refined_run}"

    def as_report(self) -> dict[str, Any]:
        profile = self.recipe.profile(self.policy)
        dims = self.dimensions
        row_bytes = dims.n_channels * dims.roi_height * dims.roi_width
        masks_bytes = dims.n_rois * row_bytes
        identity_bytes = sum(
            int(np.prod(record["shape"], dtype=np.int64))
            * np.dtype(record["dtype"]).itemsize
            for path, record in self.source_shapes.items()
            if path != "masks_roi"
        )
        block_rows = max(1, self.source_compute_block_bytes // max(1, row_bytes))
        return {
            "recording": str(self.recording),
            "refined_run": self.refined_run,
            "refined_run_path": self.refined_run_path,
            "refined_manifest_schema_version": self.source_manifest.get(
                "schema_version"
            ),
            "refined_manifest_payload_digest": self.source_manifest.get(
                "payload_digest"
            ),
            "refined_manifest_digest": canonical_json_sha256(self.source_manifest),
            "source_identity_kind": (
                "composable_logical_units"
                if isinstance(
                    self.source, SubjectMaskQualityComposableSourceExpectation
                )
                else "whole_array_sha256"
            ),
            "active_authority_refined_run_informational": (
                self.active_authority_refined_run
            ),
            "refined_member_is_active_authority": (
                self.active_authority_refined_run == self.refined_run
            ),
            "component_labels": list(self.components.labels),
            "n_frames": dims.n_frames,
            "n_rows": dims.n_rois,
            "source_arrays": {
                path: dict(record) for path, record in self.source_shapes.items()
            },
            "decoded_read_bytes": {
                "masks_roi": int(masks_bytes),
                "identity_arrays": int(identity_bytes),
                "total": int(masks_bytes + identity_bytes),
                "formula": "n_rows * n_channels * roi_height * roi_width (uint8) "
                "+ 8 * (3 * n_rows + n_frames + 1) + n_channels",
            },
            "member_validation_bounded_sample_rows": {
                path: [list(item) for item in rows]
                for path, rows in self.member_bounded_validation_rows.items()
            },
            "compute": {
                "source_compute_block_bytes": int(self.source_compute_block_bytes),
                "source_compute_block_rows": int(block_rows),
                "source_compute_block_count": int(
                    max(1, math.ceil(dims.n_rois / block_rows))
                ),
                "compute_workers_requested": int(self.compute_workers),
                "execution": "one process, bounded thread pool, ordered single writer",
            },
            "recipe": {
                "profile_id": self.recipe.profile_id,
                "profile_version": self.recipe.profile_version,
                "policy_digest": profile.policy_digest,
                "profile_digest": profile.profile_digest,
                "policy": "registered default policy of the recipe",
            },
            "destination": {
                "output_root": str(self.output_root),
                "store": str(self.destination),
                "run_name": self.output_run,
                "run_path": f"{QUALITY_FAMILY}/{self.output_run}",
                "selector_eligible": False,
            },
            "scratch": {
                "root": str(self.scratch_root),
                "bytes_estimate": int(self.scratch_bytes_estimate),
            },
            "producer": {
                "producing_commit": self.producing_commit,
                "producing_commit_dirty": self.producing_commit_dirty,
                "code_identity_source": self.code_identity_source,
                "allow_dirty_producer": self.allow_dirty_producer,
            },
        }


def _refuse(message: str) -> RefinedMemberQualityRefusal:
    return RefinedMemberQualityRefusal(message)


def require_explicit_run_name(value: object, *, role: str) -> str:
    """Return one exact run name; refuse empty names and selector words."""

    if not isinstance(value, str):
        raise _refuse(f"{role} must be an explicit run name.")
    name = value
    if not name or name != name.strip():
        raise _refuse(f"{role} must be a nonempty run name without surrounding space.")
    if name.lower() in SELECTOR_WORDS:
        raise _refuse(
            f"{role} {name!r} is a selector word; name the exact run instead."
        )
    if (
        "/" in name
        or "\\" in name
        or name.startswith(".")
        or any(character.isspace() for character in name)
    ):
        raise _refuse(f"{role} {name!r} must be one plain archive group name.")
    return name


def resolve_driver_recipe(
    name: object, version: object | None = None
) -> SubjectMaskQualityRecipe:
    """Resolve a registered recipe this driver can run from stored masks alone."""

    try:
        recipe = subject_mask_quality_recipe_by_name(name)
        if version is not None:
            recipe = resolve_subject_mask_quality_recipe(recipe.profile_id, version)
    except ValueError as exc:
        raise _refuse(str(exc)) from exc
    if recipe.required_extra_inputs:
        raise _refuse(
            f"Quality recipe {recipe.profile_id!r} version {recipe.profile_version} "
            f"needs extra inputs {list(recipe.required_extra_inputs)!r} beyond the "
            "stored refined masks; it must be published through the raw-bound "
            "path (raw member probabilities, quality manifest v4), which this "
            "driver does not provide."
        )
    return recipe


def _require_recording(path: Path) -> Path:
    recording = Path(path).expanduser().resolve()
    if not recording.is_dir() or not (recording / "zarr.json").is_file():
        raise _refuse(f"Recording analysis Zarr is not a Zarr v3 store: {recording}")
    return recording


def _within(child: Path, parent: Path) -> bool:
    return child == parent or parent in child.parents


def _enclosing_zarr_store(path: Path) -> str | None:
    """The outermost-first ``*.zarr`` among ``path`` and its parents, if any."""

    inside_store = [
        str(item) for item in (path, *path.parents) if item.suffix == ".zarr"
    ]
    return inside_store[0] if inside_store else None


def _require_output(
    recording: Path, output_root: Path, output_run: str
) -> tuple[Path, Path]:
    root = Path(output_root).expanduser().resolve()
    destination = root / f"{output_run}.zarr"
    if _within(root, recording) or _within(recording, root / f"{output_run}.zarr"):
        raise _refuse("The output root must not be inside the recording.")
    # The shared shadow-destination guard only requires the store to be below
    # the root it is given (here the output root itself) and not to exist, so
    # it places no limit on where that root is.  Keep the store out of the
    # live recording layout <recordings>/<session>/zarr/<session>_analysis.zarr
    # and away from the purpose suffixes recording discovery globs for.
    if recording.parent.name == "zarr" and _within(root, recording.parent.parent):
        raise _refuse(
            "The output root must not be inside the recording's session directory "
            f"{recording.parent.parent}."
        )
    if output_run.endswith(RESERVED_STORE_SUFFIXES):
        raise _refuse(
            f"Output run {output_run!r} ends with a recording-store purpose suffix "
            f"{list(RESERVED_STORE_SUFFIXES)!r}; choose another name."
        )
    inside_store = _enclosing_zarr_store(root)
    if inside_store is not None:
        raise _refuse(
            f"The output root must not be inside a Zarr store: {inside_store}"
        )
    if root.exists() and not root.is_dir():
        raise _refuse(f"The output root is not a directory: {root}")
    try:
        destination = require_safe_subject_mask_quality_shadow_destination(
            destination, shadow_root=root
        )
    except FileExistsError as exc:
        raise _refuse(
            f"The destination run already exists: {destination} ({exc})"
        ) from exc
    except ValueError as exc:
        raise _refuse(str(exc)) from exc
    return root, destination


def _require_scratch(
    scratch_root: Path, *, recording: Path, destination: Path, required_bytes: int
) -> Path:
    candidate = Path(scratch_root).expanduser()
    if not candidate.is_dir():
        raise _refuse(
            f"Scratch root must be an existing directory (it is not created): "
            f"{candidate}"
        )
    if not os.access(candidate, os.W_OK | os.X_OK):
        raise _refuse(f"Scratch root is not writable: {candidate}")
    try:
        # The directory exists, so the guard's mkdir(exist_ok=True) creates nothing.
        resolved = require_local_subject_mask_quality_scratch_root(candidate)
    except ValueError as exc:
        raise _refuse(str(exc)) from exc
    if _within(resolved, recording) or _within(resolved, destination):
        raise _refuse("Scratch root must not be inside the recording or destination.")
    free = shutil.disk_usage(resolved).free
    if free < required_bytes:
        raise _refuse(
            f"Scratch root has {free} free bytes; the run needs about {required_bytes}."
        )
    return resolved


def _member_dimensions(
    payload: Mapping[str, Any],
) -> tuple[SubjectMaskDimensions, SubjectMaskComponentRegistry]:
    logical = payload.get("logical_schema")
    if not isinstance(logical, Mapping):
        raise _refuse("Refined member manifest lacks its logical schema.")
    raw_dims = logical.get("dimensions")
    raw_components = logical.get("components")
    if not isinstance(raw_dims, Mapping) or not isinstance(raw_components, Mapping):
        raise _refuse("Refined member manifest lacks dimensions or components.")
    try:
        dimensions = SubjectMaskDimensions(
            n_frames=raw_dims.get("n_frames"),
            n_rois=raw_dims.get("n_rois"),
            n_channels=raw_dims.get("n_channels"),
            roi_height=raw_dims.get("roi_height"),
            roi_width=raw_dims.get("roi_width"),
        )
        components = SubjectMaskComponentRegistry(tuple(raw_components["labels"]))
    except (KeyError, TypeError, ValueError) as exc:
        raise _refuse(f"Refined member manifest dimensions are invalid: {exc}") from exc
    if (
        dict(raw_dims) != dimensions.as_manifest()
        or dict(raw_components) != components.as_manifest()
    ):
        raise _refuse("Refined member manifest dimensions are not canonical.")
    return dimensions, components


def _open_refined_member(
    recording: Path, refined_run: str
) -> tuple[Any, dict[str, Any], SubjectMaskDimensions, SubjectMaskComponentRegistry]:
    member_path = recording / REFINED_FAMILY / refined_run
    if not (member_path / "zarr.json").is_file():
        raise _refuse(
            f"Refined subject-mask run is missing: {REFINED_FAMILY}/{refined_run}"
        )
    errors = validate_persisted_subject_mask_core_publication(
        recording, family=REFINED_FAMILY, run_id=refined_run
    )
    if errors:
        raise _refuse(
            f"Refined subject-mask run {refined_run!r} is incomplete or lacks a "
            "valid run manifest: " + "; ".join(errors)
        )
    run = zarr.open_group(str(member_path), mode="r", use_consolidated=False)
    manifest = run.attrs.get(SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE)
    if not isinstance(manifest, Mapping):
        raise _refuse("Refined subject-mask run lacks its run manifest.")
    manifest = dict(manifest)
    payload = manifest["payload"]
    if payload.get("kind") != "refined_dense_core":
        raise _refuse(
            f"Run {refined_run!r} is not a refined dense member "
            f"(kind {payload.get('kind')!r})."
        )
    if run.attrs.get(RUN_COMPLETION_STATUS_ATTR) != RUN_STATUS_COMPLETE:
        raise _refuse(f"Refined subject-mask run {refined_run!r} is not complete.")
    dimensions, components = _member_dimensions(payload)
    return run, manifest, dimensions, components


def _quality_source(
    refined_run: str,
    manifest: Mapping[str, Any],
    components: SubjectMaskComponentRegistry,
) -> SubjectMaskQualitySourceReference | SubjectMaskQualityComposableSourceExpectation:
    """Build the source binding exactly as the recording bundle publisher does."""

    documents = manifest["payload"]["logical_content"]["document"]["arrays"]
    missing = [path for path in QUALITY_SOURCE_PATHS if path not in documents]
    if missing:
        raise _refuse(f"Refined member manifest does not declare arrays {missing!r}.")
    identity = {path: dict(documents[path]) for path in QUALITY_SOURCE_PATHS}
    manifest_digest = canonical_json_sha256(manifest)
    registry_digest = canonical_json_sha256(components.as_manifest())
    try:
        if (
            identity["masks_roi"].get("digest_algorithm")
            == SUBJECT_MASK_COMPOSABLE_LOGICAL_IDENTITY_ALGORITHM
        ):
            return SubjectMaskQualityComposableSourceExpectation(
                run_name=refined_run,
                manifest_digest=manifest_digest,
                component_registry_digest=registry_digest,
                source_array_logical_identities=identity,
            )
        return SubjectMaskQualitySourceReference(
            run_name=refined_run,
            manifest_digest=manifest_digest,
            dense_array_values_sha256=str(identity["masks_roi"]["sha256"]),
            component_registry_digest=registry_digest,
            source_array_values_sha256={
                path: str(identity[path]["sha256"]) for path in QUALITY_SOURCE_PATHS
            },
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise _refuse(f"Refined member source identity is invalid: {exc}") from exc


def _source_shapes(
    run: Any, manifest: Mapping[str, Any], dimensions: SubjectMaskDimensions
) -> dict[str, dict[str, Any]]:
    documents = manifest["payload"]["logical_content"]["document"]["arrays"]
    shapes: dict[str, dict[str, Any]] = {}
    for path in QUALITY_SOURCE_PATHS:
        if path not in run:
            raise _refuse(f"Refined member lacks array {path!r}.")
        array = run[path]
        record = {
            "shape": [int(value) for value in array.shape],
            "dtype": str(np.dtype(array.dtype)),
        }
        declared = documents[path]
        if record["shape"] != declared.get("shape") or record["dtype"] != declared.get(
            "dtype"
        ):
            raise _refuse(f"Refined member array {path!r} differs from its manifest.")
        shapes[path] = record
    if shapes["frame_row_offsets"]["shape"] != [dimensions.n_frames + 1]:
        raise _refuse("Refined member frame_row_offsets do not match n_frames.")
    return shapes


def _bounded_validation_rows(manifest: Mapping[str, Any]) -> dict[str, list[list[int]]]:
    samples = (
        manifest["payload"].get("write_receipt", {}).get("bounded_reopen_samples", {})
    )
    return {
        str(path): [[int(item["start_row"]), int(item["stop_row"])] for item in rows]
        for path, rows in samples.items()
        if path in QUALITY_SOURCE_PATHS
    }


def _active_authority_refined_run(recording: Path) -> str | None:
    """Informational only: the active bundle's refined member, if any."""

    try:
        attributes = json.loads((recording / "zarr.json").read_text("utf-8")).get(
            "attributes", {}
        )
        authority = attributes.get("subject_mask_authority")
        members = authority.get("members") if isinstance(authority, Mapping) else None
        refined = members.get("refined") if isinstance(members, Mapping) else None
        run_id = refined.get("run_id") if isinstance(refined, Mapping) else None
    except (OSError, ValueError, AttributeError):
        return None
    return str(run_id) if run_id else None


def _require_known_producing_code(identity: Mapping[str, Any]) -> tuple[str, bool]:
    """The identity's commit and dirty flag, or a refusal that says why not."""

    known = known_commit_and_dirty(identity)
    if known is not None:
        return known
    raise _refuse(
        "The producing commit and its dirty state must be known to publish a "
        "quality run ("
        + describe_unknown_git_identity(
            identity, git_timeout_seconds=PRODUCING_CODE_GIT_TIMEOUT_SECONDS
        )
        + ")."
    )


def _producing_code_identity() -> tuple[str, bool, str | None]:
    """The commit and dirty state of the code running this driver."""

    identity = git_identity(git_timeout_seconds=PRODUCING_CODE_GIT_TIMEOUT_SECONDS)
    sha, dirty = _require_known_producing_code(identity)
    source = identity.get("code_identity_source")
    return sha, dirty, (str(source) if source is not None else None)


def require_clean_quality_producer(
    producing_commit: str,
    producing_commit_dirty: bool,
    *,
    allow_dirty_producer: bool = False,
) -> None:
    """Refuse to publish from a dirty tree, unless explicitly overridden.

    The run records its producing commit and dirty flag either way; a run made
    from uncommitted code is refused by default, and ``allow_dirty_producer``
    (tests and development only) admits it, recorded in the run provenance.
    """

    if type(allow_dirty_producer) is not bool:
        raise _refuse("allow_dirty_producer must be an exact bool.")
    if producing_commit_dirty and not allow_dirty_producer:
        raise _refuse(
            f"{CREATED_BY} refuses to publish a quality run from a dirty tree at "
            f"commit {producing_commit!r}. Re-run the producer from a clean commit, "
            "or pass --allow-dirty-producer (tests and development only; recorded "
            "in the run provenance)."
        )


def _environment_record() -> dict[str, Any]:
    """The repository's environment record, captured and never blocking.

    The same ``environment`` summary ``run_provenance.system_context`` records,
    plus the environment identity; the GPU probe is skipped (CPU-only driver).
    """

    record: dict[str, Any] = {}
    try:
        record["environment_identity"] = system_metadata.get_environment_identity()
    except Exception as exc:  # noqa: BLE001 - captured, never blocks
        record["environment_identity_unavailable_reason"] = str(exc)
    try:
        record["environment"] = system_metadata.get_environment_summary()
    except Exception as exc:  # noqa: BLE001 - captured, never blocks
        record["environment_unavailable_reason"] = str(exc)
    return record


def build_quality_run_provenance(
    plan: "RefinedMemberQualityPlan", *, command: str | None = None
) -> dict[str, Any]:
    """The ``run_provenance`` record sealed into the driver's quality run.

    The record reads the producing-code identity again (same git bound as the
    plan) and refuses unless its commit and dirty flag equal those the plan
    recorded. ``apply`` builds its plan in the same process immediately before
    this call, so both reads happen at the start of ``apply``, before any
    quality is computed: the check guards against the two reads disagreeing.
    It does not compare against a separate earlier ``plan`` invocation, and it
    does not detect a change to the checkout while the run is being computed.
    """

    profile = plan.recipe.profile(plan.policy)
    provenance = build_writer_run_provenance(
        command=command or (" ".join(sys.argv) if sys.argv else CREATED_BY),
        params={
            "driver": CREATED_BY,
            "quality_recipe": {
                "profile_id": plan.recipe.profile_id,
                "profile_version": plan.recipe.profile_version,
                "policy_digest": profile.policy_digest,
                "profile_digest": profile.profile_digest,
            },
            "output_run": plan.output_run,
            "compute_workers": plan.compute_workers,
            "source_compute_block_bytes": plan.source_compute_block_bytes,
            "allow_dirty_producer": plan.allow_dirty_producer,
        },
        input_run_ids={REFINED_FAMILY: plan.refined_run},
        input_artifacts=[
            {
                "role": "refined_subject_mask_member",
                "path": str(plan.recording / plan.refined_run_path),
                "manifest_digest": canonical_json_sha256(plan.source_manifest),
                "manifest_payload_digest": plan.source_manifest.get("payload_digest"),
            }
        ],
        git_timeout_seconds=PRODUCING_CODE_GIT_TIMEOUT_SECONDS,
    )
    _require_known_producing_code(provenance)
    # The plan's commit and dirty flag against the identity just read (both
    # at apply start; see the docstring), not against an earlier plan run.
    if (
        provenance.get("git_sha") != plan.producing_commit
        or provenance.get("git_dirty") is not plan.producing_commit_dirty
    ):
        raise _refuse(
            "The producing code changed between plan and apply "
            f"({plan.producing_commit!r} dirty={plan.producing_commit_dirty} -> "
            f"{provenance.get('git_sha')!r} dirty={provenance.get('git_dirty')})."
        )
    provenance["system"] = _environment_record()
    return provenance


def quality_run_producer(run: Any) -> dict[str, Any]:
    """Read and check the producing-code binding of a driver-made quality run."""

    provenance = run.attrs.get(RUN_PROVENANCE_ATTR)
    check = validate_run_provenance(
        provenance if isinstance(provenance, Mapping) else None
    )
    sha = provenance.get("git_sha") if isinstance(provenance, Mapping) else None
    dirty = provenance.get("git_dirty") if isinstance(provenance, Mapping) else None
    if (
        not check.valid
        or not isinstance(sha, str)
        or len(sha) != 40
        or type(dirty) is not bool
    ):
        raise _refuse(
            "Quality run records no valid producing-code provenance "
            f"({RUN_PROVENANCE_ATTR}: commit and dirty flag); it was not published "
            "by this driver with the producing-code binding."
        )
    system = provenance.get("system") if isinstance(provenance, Mapping) else None
    system = system if isinstance(system, Mapping) else {}
    environment = system.get("environment")
    environment = environment if isinstance(environment, Mapping) else {}
    params = provenance.get("params")
    params = params if isinstance(params, Mapping) else {}
    return {
        "producing_commit": sha,
        "producing_commit_dirty": dirty,
        "code_identity_source": provenance.get("code_identity_source"),
        "allow_dirty_producer": params.get("allow_dirty_producer"),
        "fisheye_version": provenance.get("fisheye_version"),
        "environment_identity": system.get("environment_identity"),
        "python_executable": environment.get("python_executable"),
        "python_version": environment.get("python_version"),
        "binding": (
            f"group attribute {RUN_PROVENANCE_ATTR!r}, bound by the sealed "
            "manifest's metadata_declarations_digest"
        ),
    }


def _quality_dimensions(
    dimensions: SubjectMaskDimensions, recipe: SubjectMaskQualityRecipe, policy: Any
) -> SubjectMaskQualityDimensions:
    profile = recipe.profile(policy)
    return SubjectMaskQualityDimensions(
        n_frames=dimensions.n_frames,
        n_rois=dimensions.n_rois,
        n_channels=dimensions.n_channels,
        roi_height=dimensions.roi_height,
        roi_width=dimensions.roi_width,
        n_component_metrics=len(profile.component_metrics),
        n_observation_metrics=len(profile.observation_metrics),
    )


def plan_refined_member_quality(
    *,
    analysis_zarr: Path,
    refined_run: str,
    quality_recipe: str,
    quality_recipe_version: int | None,
    output_run: str,
    output_root: Path,
    scratch_root: Path,
    compute_workers: int = 1,
    source_compute_block_bytes: int = DEFAULT_SOURCE_COMPUTE_BLOCK_BYTES,
    allow_dirty_producer: bool = False,
) -> RefinedMemberQualityPlan:
    """Resolve and validate everything ``apply`` needs; create nothing."""

    refined_name = require_explicit_run_name(refined_run, role="Refined run")
    output_name = require_explicit_run_name(output_run, role="Output run")
    recipe = resolve_driver_recipe(quality_recipe, quality_recipe_version)
    if type(compute_workers) is not int or compute_workers <= 0:
        raise _refuse("compute_workers must be a positive integer.")
    if type(source_compute_block_bytes) is not int or source_compute_block_bytes <= 0:
        raise _refuse("source_compute_block_bytes must be a positive integer.")
    recording = _require_recording(analysis_zarr)
    root, destination = _require_output(recording, output_root, output_name)
    run, manifest, dimensions, components = _open_refined_member(
        recording, refined_name
    )
    source = _quality_source(refined_name, manifest, components)
    shapes = _source_shapes(run, manifest, dimensions)
    policy = recipe.default_policy()
    plans = plan_subject_mask_quality_storage(
        _quality_dimensions(dimensions, recipe, policy)
    )
    scratch_bytes = sum(
        int(np.prod(entry.plan.logical_shape, dtype=np.int64))
        * np.dtype(entry.plan.logical_dtype).itemsize
        for entry in plans.entries
    )
    scratch = _require_scratch(
        scratch_root,
        recording=recording,
        destination=destination,
        required_bytes=scratch_bytes,
    )
    # Last, so every input refusal is reported first.
    producing_commit, producing_dirty, code_source = _producing_code_identity()
    require_clean_quality_producer(
        producing_commit, producing_dirty, allow_dirty_producer=allow_dirty_producer
    )
    return RefinedMemberQualityPlan(
        recording=recording,
        refined_run=refined_name,
        source_manifest=manifest,
        source=source,
        components=components,
        dimensions=dimensions,
        source_shapes=shapes,
        recipe=recipe,
        policy=policy,
        output_root=root,
        destination=destination,
        output_run=output_name,
        scratch_root=scratch,
        compute_workers=int(compute_workers),
        source_compute_block_bytes=int(source_compute_block_bytes),
        scratch_bytes_estimate=int(scratch_bytes),
        member_bounded_validation_rows=_bounded_validation_rows(manifest),
        active_authority_refined_run=_active_authority_refined_run(recording),
        producing_commit=producing_commit,
        producing_commit_dirty=producing_dirty,
        code_identity_source=code_source,
        allow_dirty_producer=allow_dirty_producer,
    )


def summarize_quality_run(
    run: Any, manifest: Mapping[str, Any], components: Sequence[str]
) -> dict[str, Any]:
    """Count proposed-unusable rows and set observation flag bits, by block."""

    labels = list(components)
    profile = manifest["payload"]["logical_schema"]["profile"]
    flag_map = {
        int(bit): str(label) for bit, label in profile["observation_flag_map"].items()
    }
    component_usable = run["proposed_component_usable"]
    observation_usable = run["proposed_observation_usable"]
    flags = run["observation_quality_flags"]
    n_rows = int(observation_usable.shape[0])
    component_unusable = np.zeros((len(labels),), dtype=np.int64)
    observation_unusable = 0
    flag_counts = {bit: 0 for bit in flag_map}
    undeclared_rows = 0
    declared_mask = np.uint64(sum(flag_map))
    for start in range(0, n_rows, _SUMMARY_BLOCK_ROWS):
        stop = min(start + _SUMMARY_BLOCK_ROWS, n_rows)
        usable = np.asarray(component_usable[start:stop], dtype=bool)
        component_unusable += np.sum(~usable, axis=0, dtype=np.int64)
        observation_unusable += int(
            np.count_nonzero(~np.asarray(observation_usable[start:stop], dtype=bool))
        )
        block = np.asarray(flags[start:stop]).astype(np.uint64)
        for bit in flag_counts:
            flag_counts[bit] += int(np.count_nonzero(block & np.uint64(bit)))
        undeclared_rows += int(np.count_nonzero(block & ~declared_mask))
    per_component = {
        label: int(component_unusable[index]) for index, label in enumerate(labels)
    }
    return {
        "n_rows": n_rows,
        "rows_proposed_unusable_by_component": {
            label: per_component[label]
            for label in EYE_COMPONENTS
            if label in per_component
        },
        "rows_proposed_unusable_all_components": per_component,
        "rows_observation_unusable": int(observation_unusable),
        "observation_flag_counts": [
            {"bit": bit, "name": flag_map[bit], "rows": flag_counts[bit]}
            for bit in sorted(flag_map)
        ],
        "observation_flag_rows_with_undeclared_bits": int(undeclared_rows),
    }


class _PathOnlyPlans:
    """The array paths of a persisted plan, enough for declaration-map loading."""

    def __init__(self, paths: Sequence[str]) -> None:
        self.entries = tuple(
            type("_Entry", (), {"rule": type("_Rule", (), {"path": path})()})()
            for path in paths
        )


def _sealed_quality_run_errors(
    store: Path,
    run_name: str,
    *,
    source_manifest: Mapping[str, Any],
    use_consolidated: bool = False,
) -> tuple[tuple[str, ...], Any, Mapping[str, Any] | None]:
    """Every reason the sealed run at ``store`` does not validate.

    The metadata declarations always compare the run's direct ``zarr.json``
    files with the store root's consolidated map.  ``use_consolidated``
    selects how the run's attributes and arrays are opened: directly (the
    default; a standalone store) or through the root's consolidated metadata
    (a run published into a recording archive).
    """

    run_path = store / QUALITY_FAMILY / run_name
    if not (run_path / "zarr.json").is_file():
        return (f"quality run is missing: {run_path}",), None, None
    try:
        if use_consolidated:
            view = open_zarr_root(store, mode="r", use_consolidated=True)
            run = view[f"{QUALITY_FAMILY}/{run_name}"]
        else:
            run = zarr.open_group(str(run_path), mode="r", use_consolidated=False)
        manifest = run.attrs.get(SUBJECT_MASK_QUALITY_RUN_MANIFEST_ATTRIBUTE)
        if not isinstance(manifest, Mapping):
            return ("quality run_manifest is absent",), run, None
        manifest = dict(manifest)
        paths = [
            str(item["path"]) for item in manifest["payload"]["storage_plan"]["arrays"]
        ]
        direct, consolidated = subject_mask_quality_metadata_declaration_maps(
            store, run_id=run_name, plans=_PathOnlyPlans(paths)
        )
        arrays = {
            path: run[path] for path in SUBJECT_MASK_QUALITY_SCHEMA_V1.binding_paths
        }
        errors = list(
            validate_subject_mask_quality_publication(
                manifest,
                direct_metadata_declarations=direct,
                consolidated_metadata_declarations=consolidated,
                arrays=arrays,
                source_manifest=source_manifest,
            )
        )
        if run.attrs.get("status") != "complete":
            errors.append("quality run status is not complete")
        if run.attrs.get(RUN_COMPLETION_CONTRACT_ATTR) != RUN_COMPLETION_CONTRACT:
            errors.append("quality run completion contract is absent")
        if run.attrs.get(RUN_COMPLETION_STATUS_ATTR) != RUN_STATUS_COMPLETE:
            errors.append("quality run completion marker is not complete")
        if run.attrs.get("stage_selector_eligible") is not False:
            errors.append("quality run is selector eligible")
        family = (
            view[QUALITY_FAMILY]
            if use_consolidated
            else zarr.open_group(
                str(store / QUALITY_FAMILY), mode="r", use_consolidated=False
            )
        )
        selected = [
            name for name in _SELECTOR_ATTRIBUTES if family.attrs.get(name) == run_name
        ]
        if selected:
            errors.append(f"quality run is selected by {selected!r}")
    except Exception as exc:  # noqa: BLE001 - every reopen failure is a refusal
        return (f"{type(exc).__name__}: {exc}",), None, None
    return tuple(errors), run, manifest


def _bindings_report(manifest: Mapping[str, Any]) -> dict[str, Any]:
    payload = manifest["payload"]
    profile = payload["logical_schema"]["profile"]
    return {
        "manifest": {
            "schema_id": manifest.get("schema_id"),
            "schema_version": manifest.get("schema_version"),
            "payload_digest": manifest.get("payload_digest"),
            "manifest_digest": canonical_json_sha256(manifest),
        },
        "recipe": {
            "profile_id": profile["profile_id"],
            "profile_version": profile["profile_version"],
            "policy_digest": profile["policy_digest"],
            "profile_digest": profile["profile_digest"],
        },
        "source_bindings": dict(payload["source_refined_subject_mask_snapshot"]),
    }


def _report(command: str, status: str, **fields: Any) -> dict[str, Any]:
    return {
        "schema_id": REPORT_SCHEMA_ID,
        "schema_version": REPORT_SCHEMA_VERSION,
        "command": command,
        "status": status,
        **fields,
    }


def apply_refined_member_quality(**kwargs: Any) -> dict[str, Any]:
    """Plan, publish through the existing inline publisher, and read back."""

    started = time.perf_counter()
    plan = plan_refined_member_quality(**kwargs)
    return _apply_planned_quality(plan, started=started)


def _apply_planned_quality(
    plan: RefinedMemberQualityPlan, *, started: float
) -> dict[str, Any]:
    """``apply`` after its plan: publish inline, read back, summarize."""

    planned = time.perf_counter()
    member = zarr.open_group(
        str(plan.recording / plan.refined_run_path), mode="r", use_consolidated=False
    )
    publication = publish_selector_ineligible_subject_mask_quality_snapshot(
        {path: member[path] for path in QUALITY_SOURCE_PATHS},
        n_frames=plan.dimensions.n_frames,
        components=plan.components,
        source=plan.source,
        source_manifest=plan.source_manifest,
        destination=plan.destination,
        run_id=plan.output_run,
        shadow_root=plan.output_root,
        scratch_root=plan.scratch_root,
        policy=plan.policy,
        source_compute_block_bytes=plan.source_compute_block_bytes,
        compute_workers=plan.compute_workers,
        created_by=CREATED_BY,
        run_provenance=build_quality_run_provenance(plan),
        # Over a per-row-unit refined member, seal the verified unit identity
        # (the member manifest's own masks_roi declaration) so a consumer can
        # compare it with that manifest from metadata alone.  No effect on a
        # whole-array member.
        seal_verified_composable_source=True,
    )
    published = time.perf_counter()
    errors, run, manifest = _sealed_quality_run_errors(
        plan.destination, plan.output_run, source_manifest=plan.source_manifest
    )
    if errors or manifest is None:
        raise RuntimeError(
            "Sealed quality run failed read-back validation: " + "; ".join(errors)
        )
    if manifest != dict(publication.manifest):
        raise RuntimeError("Sealed quality run manifest differs from the publication.")
    producer = quality_run_producer(run)
    summary = summarize_quality_run(run, manifest, plan.components.labels)
    finished = time.perf_counter()
    return _report(
        "apply",
        "sealed",
        recording=str(plan.recording),
        refined_run=plan.refined_run,
        refined_run_path=plan.refined_run_path,
        destination={
            "output_root": str(plan.output_root),
            "store": str(plan.destination),
            "run_name": plan.output_run,
            "run_path": f"{QUALITY_FAMILY}/{plan.output_run}",
            "selector_eligible": False,
        },
        **_bindings_report(manifest),
        producer=producer,
        durations_seconds={
            "plan": planned - started,
            "publish": published - planned,
            "readback_validation_and_summary": finished - published,
            "total": finished - started,
            "publisher_phases": dict(publication.phase_seconds),
        },
        summary=summary,
        plan=plan.as_report(),
    )


def validate_refined_member_quality(
    *,
    analysis_zarr: Path,
    refined_run: str,
    output_run: str,
    output_root: Path | None,
    quality_recipe: str | None = None,
    quality_recipe_version: int | None = None,
) -> dict[str, Any]:
    """Validate a sealed run against the named member's manifest; read-only.

    With ``output_root`` the standalone run ``<output_root>/<output_run>.zarr``
    is validated (direct view).  With ``output_root=None`` the run imported
    into the recording, ``subject_mask_quality_runs/<output_run>``, is
    validated through the recording's consolidated metadata.
    """

    started = time.perf_counter()
    refined_name = require_explicit_run_name(refined_run, role="Refined run")
    output_name = require_explicit_run_name(output_run, role="Output run")
    recording = _require_recording(analysis_zarr)
    _run, source_manifest, _dimensions, components = _open_refined_member(
        recording, refined_name
    )
    in_recording = output_root is None
    store = (
        recording
        if in_recording
        else Path(output_root).expanduser().resolve() / f"{output_name}.zarr"
    )
    run, manifest, producer = _require_valid_quality_run(
        store,
        output_name,
        refined_name=refined_name,
        source_manifest=source_manifest,
        quality_recipe=quality_recipe,
        quality_recipe_version=quality_recipe_version,
        use_consolidated=in_recording,
    )
    summary = summarize_quality_run(run, manifest, components.labels)
    destination: dict[str, Any] = {
        "output_root": (
            None if in_recording else str(Path(output_root).expanduser().resolve())
        ),
        "store": str(store),
        "run_name": output_name,
        "run_path": f"{QUALITY_FAMILY}/{output_name}",
        "selector_eligible": False,
    }
    if in_recording:
        destination.update(in_recording=True, metadata_view="consolidated")
    return _report(
        "validate",
        "valid",
        recording=str(recording),
        refined_run=refined_name,
        refined_run_path=f"{REFINED_FAMILY}/{refined_name}",
        destination=destination,
        **_bindings_report(manifest),
        producer=producer,
        durations_seconds={"total": time.perf_counter() - started},
        summary=summary,
    )


def _require_valid_quality_run(
    store: Path,
    run_name: str,
    *,
    refined_name: str,
    source_manifest: Mapping[str, Any],
    quality_recipe: str | None,
    quality_recipe_version: int | None,
    use_consolidated: bool = False,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """``validate``'s checks: sealed run, member binding, recipe, producer."""

    errors, run, manifest = _sealed_quality_run_errors(
        store,
        run_name,
        source_manifest=source_manifest,
        use_consolidated=use_consolidated,
    )
    if errors or manifest is None:
        raise _refuse(
            f"Quality run {run_name!r} in {store} does not validate: "
            + "; ".join(errors)
        )
    source = manifest["payload"]["source_refined_subject_mask_snapshot"]
    if source.get("run_name") != refined_name:
        raise _refuse(
            f"Quality run binds refined run {source.get('run_name')!r}, not "
            f"{refined_name!r}."
        )
    if source.get("source_identity_kind") == "composable_logical_arrays_v1":
        # Metadata-only: a composable source must be exactly the member
        # manifest's own array declarations.  (A whole-array source over a
        # per-row-unit member, as runs made before the composable seal carry,
        # has no same-rule declaration to compare and is accepted as before.)
        declared = source_manifest["payload"]["logical_content"]["document"]["arrays"]
        identities = source.get("source_array_logical_identities")
        if not isinstance(identities, Mapping) or {
            path: dict(record) for path, record in identities.items()
        } != {path: dict(declared[path]) for path in QUALITY_SOURCE_PATHS}:
            raise _refuse(
                f"Quality run {run_name!r} binds composable source identities that "
                f"differ from refined member {refined_name!r}'s manifest."
            )
    profile = manifest["payload"]["logical_schema"]["profile"]
    if quality_recipe is not None:
        recipe = resolve_driver_recipe(quality_recipe, quality_recipe_version)
        if (profile["profile_id"], profile["profile_version"]) != recipe.key:
            raise _refuse(
                f"Quality run was made with recipe {profile['profile_id']!r} "
                f"version {profile['profile_version']}, not {recipe.profile_id!r} "
                f"version {recipe.profile_version}."
            )
    producer = quality_run_producer(run)
    return run, dict(manifest), producer


# ---------------------------------------------------------------------------
# import: publish a validated standalone run into the recording archive
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ImportPaths:
    recording: Path
    standalone: Path
    run_name: str
    run_path: str
    local_run: Path
    target_run: Path


def _import_paths(recording: Path, output_root: Path, output_run: str) -> _ImportPaths:
    standalone = Path(output_root).expanduser().resolve() / f"{output_run}.zarr"
    if _within(standalone, recording) or _within(recording, standalone):
        raise _refuse(
            "The standalone store and the recording must be distinct, non-nested "
            f"stores: {standalone} and {recording}."
        )
    if not standalone.is_dir() or not (standalone / "zarr.json").is_file():
        raise _refuse(f"Standalone store is not a Zarr v3 store: {standalone}")
    run_path = _recording_run_path(output_run)
    local_run = standalone / QUALITY_FAMILY / output_run
    if not local_run.is_dir() or local_run.is_symlink():
        raise _refuse(f"Standalone run {local_run} does not exist.")
    links = [path for path in local_run.rglob("*") if path.is_symlink()]
    if links:
        raise _refuse(
            f"Standalone run {local_run} contains symbolic links: {links[:3]}."
        )
    return _ImportPaths(
        recording=recording,
        standalone=standalone,
        run_name=output_run,
        run_path=run_path,
        local_run=local_run,
        target_run=_recording_target_run(recording, output_run),
    )


def _recording_run_path(run_name: str) -> str:
    return f"{QUALITY_FAMILY}/{run_name}"


def _recording_target_run(recording: Path, run_name: str) -> Path:
    return recording / QUALITY_FAMILY / run_name


def _run_name_presence(recording: Path, run_name: str) -> list[str]:
    """Where a quality run name is already present in the recording.

    On disk, in direct metadata or in consolidated metadata.  Needs no
    standalone store, so ``materialize`` can refuse a spent name before it
    computes anything and can inspect the recording after a failure.
    """

    target_run = _recording_target_run(recording, run_name)
    run_path = _recording_run_path(run_name)
    found: list[str] = []
    if target_run.exists() or target_run.is_symlink():
        found.append(f"directory {target_run}")
    for consolidated in (False, True):
        try:
            root = open_zarr_root(recording, mode="r", use_consolidated=consolidated)
        except Exception:
            if consolidated:
                continue  # no consolidated metadata generation yet
            raise
        try:
            node = root.get(run_path)
        except Exception:
            node = None
        if node is not None:
            found.append("consolidated metadata" if consolidated else "direct metadata")
    return found


def _refuse_existing_run_name(recording: Path, run_name: str) -> None:
    present = _run_name_presence(recording, run_name)
    if present:
        raise _refuse(
            f"{_recording_run_path(run_name)} already exists in {recording} "
            f"({', '.join(present)}); an import never replaces a run."
        )


def _target_presence(paths: _ImportPaths) -> list[str]:
    """Where the target run name is already present (disk, direct or consolidated)."""

    return _run_name_presence(paths.recording, paths.run_name)


def _refuse_existing_target(paths: _ImportPaths) -> None:
    _refuse_existing_run_name(paths.recording, paths.run_name)


def _require_copy_backend(copy_backend: object) -> None:
    if copy_backend not in ("python", "rsync"):
        raise _refuse(f"Unsupported copy backend {copy_backend!r}.")


def _file_digests(root: Path) -> dict[str, str]:
    digests: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            digests[path.relative_to(root).as_posix()] = digest.hexdigest()
    return digests


def _copy_differences(copy: Path, standalone_digests: Mapping[str, str]) -> list[str]:
    """How a copied run differs from the validated standalone bytes.

    Every file must be byte-identical except the run group's own
    ``zarr.json``, whose attributes may differ only by the publication owner
    the atomic publisher stamps on the hidden copy (a transport attribute the
    sealed manifest's metadata-declarations digest redacts).
    """

    observed = _file_digests(copy)
    differences: list[str] = []
    if set(observed) != set(standalone_digests):
        mismatched = sorted(set(observed) ^ set(standalone_digests))
        differences.append(f"file set differs: {mismatched[:5]}")
    differences.extend(
        f"{name} bytes differ"
        for name in sorted(set(observed) & set(standalone_digests))
        if name != "zarr.json" and observed[name] != standalone_digests[name]
    )
    return differences


def _run_document_differences(copy: Path, standalone_run: Path) -> list[str]:
    copied = json.loads((copy / "zarr.json").read_text("utf-8"))
    original = json.loads((standalone_run / "zarr.json").read_text("utf-8"))
    copied_attrs = dict(copied.pop("attributes", {}) or {})
    original_attrs = dict(original.pop("attributes", {}) or {})
    differences: list[str] = []
    if copied != original:
        differences.append("run group declaration differs outside its attributes")
    owner = copied_attrs.pop(ATOMIC_PUBLICATION_OWNER_ATTR, None)
    if ATOMIC_PUBLICATION_OWNER_ATTR in original_attrs:
        differences.append(
            f"standalone run already carries {ATOMIC_PUBLICATION_OWNER_ATTR!r}"
        )
    if not isinstance(owner, str) or not owner:
        differences.append(f"copy lacks its {ATOMIC_PUBLICATION_OWNER_ATTR!r}")
    if copied_attrs != original_attrs:
        changed = sorted(
            name
            for name in set(copied_attrs) | set(original_attrs)
            if copied_attrs.get(name) != original_attrs.get(name)
        )
        differences.append(f"run group attributes differ: {changed}")
    return differences


def _transport_only_copy_check(
    copy: Path, standalone_run: Path, standalone_digests: Mapping[str, str] | None
) -> dict[str, Any]:
    if standalone_digests is None:
        differences = ["the standalone run was not validated first"]
    else:
        differences = _copy_differences(copy, standalone_digests)
        if not differences:
            differences = _run_document_differences(copy, standalone_run)
    return {
        "valid": not differences,
        "check": "byte_identical_to_validated_standalone_run_except_publication_owner",
        "differences": differences,
    }


def _root_attributes(recording: Path) -> dict[str, Any]:
    document = json.loads((recording / "zarr.json").read_text("utf-8"))
    return json.loads(json.dumps(document.get("attributes") or {}))


def _json_attrs(group: Any) -> dict[str, Any]:
    return json.loads(json.dumps(dict(group.attrs), default=str))


def _remove_created_empty_family(recording: Path, created: bool) -> bool:
    """Undo the runs-parent group this import created, when nothing is in it."""

    if not created:
        return False
    allowed_attrs = {COMPLETION_EPOCH_ATTR, PALETTE_STORE_EPOCH_ATTR}
    directory = recording / QUALITY_FAMILY
    with archive_metadata_publication_lock(recording):
        if not directory.is_dir() or sorted(
            path.name for path in directory.iterdir()
        ) != ["zarr.json"]:
            return False
        try:
            document = json.loads((directory / "zarr.json").read_text("utf-8"))
        except (OSError, ValueError):
            return False
        if document.get("node_type") != "group" or not set(
            document.get("attributes") or {}
        ) <= allowed_attrs:
            return False
        (directory / "zarr.json").unlink()
        directory.rmdir()
    return True


def _import_inputs(
    *,
    analysis_zarr: Path,
    refined_run: str,
    output_run: str,
    output_root: Path,
) -> tuple[_ImportPaths, Mapping[str, Any], SubjectMaskComponentRegistry]:
    refined_name = require_explicit_run_name(refined_run, role="Refined run")
    output_name = require_explicit_run_name(output_run, role="Output run")
    recording = _require_recording(analysis_zarr)
    paths = _import_paths(recording, output_root, output_name)
    _run, source_manifest, _dimensions, components = _open_refined_member(
        recording, refined_name
    )
    return paths, source_manifest, components


def _validate_standalone_for_import(
    paths: _ImportPaths,
    *,
    refined_name: str,
    source_manifest: Mapping[str, Any],
    quality_recipe: str | None,
    quality_recipe_version: int | None,
) -> dict[str, Any]:
    """``validate`` on the standalone run, with its bytes pinned before and after."""

    before = _file_digests(paths.local_run)
    run, manifest, producer = _require_valid_quality_run(
        paths.standalone,
        paths.run_name,
        refined_name=refined_name,
        source_manifest=source_manifest,
        quality_recipe=quality_recipe,
        quality_recipe_version=quality_recipe_version,
    )
    if manifest["payload"].get("run_id") != paths.run_name:
        raise _refuse(
            f"Standalone run manifest names run {manifest['payload'].get('run_id')!r}, "
            f"not {paths.run_name!r}."
        )
    inventory = tree_inventory(paths.local_run, hash_content=True)
    if _file_digests(paths.local_run) != before:
        raise _refuse("The standalone run changed while it was being validated.")
    return {
        "run": run,
        "manifest": manifest,
        "producer": producer,
        "digests": before,
        "inventory": inventory,
    }


def plan_refined_member_quality_import(
    *,
    analysis_zarr: Path,
    refined_run: str,
    output_run: str,
    output_root: Path,
    quality_recipe: str | None = None,
    quality_recipe_version: int | None = None,
) -> dict[str, Any]:
    """Describe the import of a standalone run into the recording; writes nothing.

    Runs every check ``import --apply`` runs before copying: the full
    ``validate`` of the standalone run against the named refined member in
    the recording, and the refusal of a run name already present.
    """

    paths, source_manifest, _components = _import_inputs(
        analysis_zarr=analysis_zarr,
        refined_run=refined_run,
        output_run=output_run,
        output_root=output_root,
    )
    _refuse_existing_target(paths)
    validated = _validate_standalone_for_import(
        paths,
        refined_name=refined_run,
        source_manifest=source_manifest,
        quality_recipe=quality_recipe,
        quality_recipe_version=quality_recipe_version,
    )
    family_exists = (
        open_zarr_root(paths.recording, mode="r").get(QUALITY_FAMILY) is not None
    )
    inventory = validated["inventory"]
    manifest = validated["manifest"]
    return _report(
        "import",
        "planned",
        mutates_recording=False,
        **_import_report_fields(paths, refined_run),
        file_count=len(inventory.files),
        physical_bytes=inventory.physical_bytes,
        content_sha256=inventory.content_sha256,
        **_bindings_report(manifest),
        producer=validated["producer"],
        parent_groups_to_create=[] if family_exists else [QUALITY_FAMILY],
        apply_writes=[
            *(
                []
                if family_exists
                else [f"{QUALITY_FAMILY} (empty runs-parent group, completion epoch 1)"]
            ),
            f"{paths.run_path} (SHA-256-verified copy of the run group only, "
            f"plus the publisher's {ATOMIC_PUBLICATION_OWNER_ATTR!r} attribute; "
            "published by atomic rename)",
            "zarr.json at the recording root (consolidated metadata only; final "
            "visibility step)",
        ],
        selectors_touched=[],
        registry_touched=False,
        publication_lock=str(archive_metadata_publication_lock_path(paths.recording)),
    )


def _import_report_fields(paths: _ImportPaths, refined_run: str) -> dict[str, Any]:
    return {
        "recording": str(paths.recording),
        "refined_run": refined_run,
        "refined_run_path": f"{REFINED_FAMILY}/{refined_run}",
        "standalone_store": str(paths.standalone),
        "standalone_run_path": str(paths.local_run),
        "run_name": paths.run_name,
        "run_path": paths.run_path,
        "target_run_path": str(paths.target_run),
        "selector_eligible": False,
    }


def import_refined_member_quality(
    *,
    analysis_zarr: Path,
    refined_run: str,
    output_run: str,
    output_root: Path,
    quality_recipe: str | None = None,
    quality_recipe_version: int | None = None,
    copy_backend: str = "python",
) -> dict[str, Any]:
    """Publish one validated standalone run into the recording archive.

    The run group (only) becomes the named, selector-ineligible candidate
    ``subject_mask_quality_runs/<output_run>``; no selector, ``latest``,
    ``authoritative_run``, root ``subject_mask_authority`` or bundle is
    created or changed, and the standalone store's root and family labels are
    not copied.  Through :func:`atomic_publish_run_group`, under the
    recording's metadata publication lock:

    1. the standalone run passes ``validate`` against the named refined member
       of the recording, and its bytes are pinned by SHA-256;
    2. the target name must not exist; the run group is copied to a hidden
       sibling, every file's SHA-256 is compared with the validated bytes, and
       the publisher stamps its publication owner on the copy (the only
       difference allowed, a transport attribute the manifest's
       metadata-declarations digest redacts);
    3. an atomic rename makes it a child of ``subject_mask_quality_runs``
       (created with the bundle publisher's runs-parent stamp if absent);
    4. the recording root is consolidated (the final visibility step), the
       subtree's direct and consolidated declarations are compared, and the
       run is validated in place in both the direct and the consolidated
       view; its manifest and producer must equal the standalone run's, and
       the recording's root attributes and the family's attributes must be
       unchanged.

    A failure before the rename leaves the recording unchanged (a runs-parent
    group this call created is removed again) and can be retried under the
    same name.  A failure after it leaves the publisher's failed,
    selector-ineligible tombstone at the target name (consistent in both
    metadata views); ``validate`` refuses it, and the run name cannot be
    reused.
    """

    return _import_refined_member_quality(
        analysis_zarr=analysis_zarr,
        refined_run=refined_run,
        output_run=output_run,
        output_root=output_root,
        quality_recipe=quality_recipe,
        quality_recipe_version=quality_recipe_version,
        copy_backend=copy_backend,
        in_recording_check=None,
    )


def _import_refined_member_quality(
    *,
    analysis_zarr: Path,
    refined_run: str,
    output_run: str,
    output_root: Path,
    quality_recipe: str | None,
    quality_recipe_version: int | None,
    copy_backend: str,
    in_recording_check: Callable[[Any], None] | None,
) -> dict[str, Any]:
    """``import``'s body.  ``in_recording_check`` (``materialize`` only) runs
    last inside the publisher's guarded activation, after the root
    consolidation and the in-place validation in both views, with the
    published run group; if it raises, the publisher's failed-publication
    path tombstones the run exactly as for any other failure after the
    rename.  ``None`` is ``import`` unchanged."""

    paths, source_manifest, components = _import_inputs(
        analysis_zarr=analysis_zarr,
        refined_run=refined_run,
        output_run=output_run,
        output_root=output_root,
    )
    _refuse_existing_target(paths)
    _require_copy_backend(copy_backend)
    created_family = (
        open_zarr_root(paths.recording, mode="r").get(QUALITY_FAMILY) is None
    )
    root_attrs_before = _root_attributes(paths.recording)
    state: dict[str, Any] = {}

    def validate_run(path: Path) -> dict[str, Any]:
        if Path(path).resolve() == paths.local_run.resolve():
            try:
                validated = _validate_standalone_for_import(
                    paths,
                    refined_name=refined_run,
                    source_manifest=source_manifest,
                    quality_recipe=quality_recipe,
                    quality_recipe_version=quality_recipe_version,
                )
            except RefinedMemberQualityRefusal as exc:
                state["local_refusal"] = exc
                return {"valid": False, "check": "validate", "error": str(exc)}
            state.update(validated)
            return {
                "valid": True,
                "check": "validate_against_recording_refined_member",
                "content_sha256": validated["inventory"].content_sha256,
                "manifest_digest": canonical_json_sha256(validated["manifest"]),
            }
        # The hidden sibling and the renamed target: the validated bytes plus
        # the publisher's owner stamp.  The full validation in place follows
        # the root consolidation (finalize_visibility).
        return _transport_only_copy_check(
            Path(path), paths.local_run, state.get("digests")
        )

    def prepare_parents(root: Any) -> tuple[Any, ...]:
        parent = require_runs_parent(
            root, QUALITY_FAMILY, completion_epoch=COMPLETION_EPOCH_STRICT
        )
        if "parent_attrs" not in state:
            state["parent_attrs"] = _json_attrs(parent)
        return (parent,)

    def require_unchanged(root_attrs: Mapping[str, Any], parent: Any, label: str) -> None:
        attrs = _json_attrs(parent)
        if attrs != state["parent_attrs"] or any(
            attrs.get(name) == paths.run_name for name in _SELECTOR_ATTRIBUTES
        ):
            raise RuntimeError(
                f"{label} {QUALITY_FAMILY} selectors or attributes changed during "
                "import."
            )
        if dict(root_attrs) != root_attrs_before:
            raise RuntimeError(
                f"{label} recording root attributes changed during import."
            )

    def complete_run(_root: Any, parent: Any, run: Any) -> None:
        # The run was sealed complete in the standalone store; nothing is written.
        if (
            run.attrs.get(RUN_COMPLETION_STATUS_ATTR) != RUN_STATUS_COMPLETE
            or run.attrs.get("stage_selector_eligible") is not False
        ):
            raise RuntimeError(
                "Imported quality run is not a complete selector-ineligible run."
            )
        require_unchanged(_root_attributes(paths.recording), parent, "Direct")

    def verify_pointers(root: Any) -> None:
        require_unchanged(
            _root_attributes(paths.recording), root[QUALITY_FAMILY], "Direct"
        )

    def finalize_visibility(_root: Any, _parent: Any, _run: Any) -> None:
        consolidate_metadata_capture_expected_warnings(paths.recording)
        receipt = validate_direct_consolidated_subtree(
            paths.recording, subtree_path=paths.run_path
        )
        for label, consolidated in (("Direct", False), ("Consolidated", True)):
            view = open_zarr_root(
                paths.recording, mode="r", use_consolidated=consolidated
            )
            require_unchanged(_json_attrs(view), view[QUALITY_FAMILY], label)
            try:
                _run_view, manifest, producer = _require_valid_quality_run(
                    paths.recording,
                    paths.run_name,
                    refined_name=refined_run,
                    source_manifest=source_manifest,
                    quality_recipe=quality_recipe,
                    quality_recipe_version=quality_recipe_version,
                    use_consolidated=consolidated,
                )
            except RefinedMemberQualityRefusal as exc:
                raise RuntimeError(
                    f"Imported run does not validate in the recording ({label} "
                    f"view): {exc}"
                ) from exc
            if manifest != state["manifest"] or producer != state["producer"]:
                raise RuntimeError(
                    f"Imported run's manifest or producer differs from the "
                    f"validated standalone run's ({label} view)."
                )
        state["metadata_receipt"] = receipt
        if in_recording_check is not None:
            in_recording_check(_run)

    def repair_failed_publication_visibility(target_run_path: Path) -> None:
        if Path(target_run_path).resolve() != paths.target_run.resolve():
            raise RuntimeError("Quality import repair received an unexpected target.")
        consolidate_metadata_capture_expected_warnings(paths.recording)

    try:
        publication = atomic_publish_run_group(
            AtomicRunPublishSpec(
                source_zarr=paths.recording,
                local_run_path=paths.local_run,
                target_run_path=paths.target_run,
                run_name=paths.run_name,
                lock_suffix=_IMPORT_LOCK_SUFFIX,
                publish_schema_id=IMPORT_PUBLISH_SCHEMA_ID,
                policy=(
                    "validated_standalone_run_sha256_verified_copy_atomic_rename_"
                    "then_root_consolidation_then_in_place_validation"
                ),
                rollback_policy=(
                    "retain_failed_public_tombstone_leave_parent_selectors_untouched"
                ),
                content_checksum=True,
                # The operational receipt is returned, never written into the run.
                persist_run_receipt=False,
            ),
            copy_backend=copy_backend,
            validate_run=validate_run,
            prepare_parents=prepare_parents,
            complete_run=complete_run,
            verify_pointers=verify_pointers,
            activate_run=finalize_visibility,
            repair_failed_publication_visibility=repair_failed_publication_visibility,
            accept_persisted_activation_on_callback_error=False,
            payload_metadata={"standalone_store": str(paths.standalone)},
        )
    except BaseException as exc:
        if not (paths.target_run.exists() or paths.target_run.is_symlink()):
            _remove_created_empty_family(paths.recording, created_family)
        if "local_refusal" in state:
            raise state["local_refusal"] from exc
        raise
    final = _transport_only_copy_check(
        paths.target_run, paths.local_run, state["digests"]
    )
    if not final["valid"]:
        raise RuntimeError(
            "Imported run bytes differ from the validated standalone run: "
            + "; ".join(final["differences"])
        )
    view = open_zarr_root(paths.recording, mode="r", use_consolidated=True)
    run = view[paths.run_path]
    manifest = state["manifest"]
    receipt = state["metadata_receipt"]
    return _report(
        "import",
        "imported",
        mutates_recording=True,
        **_import_report_fields(paths, refined_run),
        file_count=len(state["inventory"].files),
        physical_bytes=state["inventory"].physical_bytes,
        standalone_content_sha256=state["inventory"].content_sha256,
        publication_owner={
            "attribute": ATOMIC_PUBLICATION_OWNER_ATTR,
            "value": run.attrs.get(ATOMIC_PUBLICATION_OWNER_ATTR),
        },
        **_bindings_report(manifest),
        producer=state["producer"],
        family_created=created_family,
        selectors_touched=[],
        registry_touched=False,
        direct_consolidated_metadata={
            "array_count": receipt.array_count,
            "declarations_sha256": receipt.declarations_sha256,
        },
        summary=summarize_quality_run(run, manifest, components.labels),
        publication=publication,
    )


# ---------------------------------------------------------------------------
# materialize: plan, compute, validate, import and validate in one job
# ---------------------------------------------------------------------------

MATERIALIZE_ADMISSION_RECEIPT_SCHEMA_ID = (
    "palette.subject_mask_quality.refined_member_materialize_admission_receipt"
)
MATERIALIZE_ADMISSION_RECEIPT_SCHEMA_VERSION = 1
# The materialize outcome table (also in the module docstring).
MATERIALIZE_OUTCOMES = "Outcomes of materialize, one per line:\nexit / status / failed_step / recording_state / run_name_in_recording /\nstaging_store_exists / recording_tombstone -> what the runner should do.\n(2 / refused happens only with failed_step plan, for a refusal; every\nother failure is 1 / failed.)\n\n  0 / imported / - / - / - / - / -\n      -> done; the run is in the recording (--apply).\n  0 / planned / - / - / - / - / -\n      -> read-only form passed; nothing was written.\n  2 / refused / plan / unchanged / false / false|true / null\n      -> fix the input; the name is free in the recording (true: the\n         staging destination exists; use a fresh --staging-root).\n  2 / refused / plan / run_name_already_present / true / false|true / null\n      -> use a new name (or run validate if this may be your own earlier\n         success; see below).\n  1 / failed / plan / unchanged / false / false|true / null\n      -> an error, not a refusal, while planning (e.g. an I/O error);\n         nothing was computed or written; same name (true: use a fresh\n         --staging-root).\n  1 / failed / plan / run_name_already_present / true / false|true / null\n      -> an error while planning; the name was already present; use a\n         new name.\n  2|1 / refused|failed / any / unknown / null / false|true / null\n      -> inspect the recording by hand.\n  1 / failed / compute|validate_standalone / unchanged / false / true / null\n      -> same name, fresh --staging-root.\n  1 / failed / compute / unchanged / false / false / null\n      -> failed before the staging store was created; same name, and the\n         same --staging-root may be reused.\n  1 / failed / import / unchanged / false / true / null\n      -> failed before the rename; same name, fresh --staging-root.\n  1 / failed / import / run_name_spent / true / true /\n      import_failed_publication\n      -> tombstoned by the import; use a new name.\n  1 / failed / validate_in_recording / run_name_spent / true / true /\n      final_validation_failed\n      -> the final validation failed inside the import's guarded flow and\n         the run was tombstoned; use a new name.\n  1 / failed / import / run_published / true / true / null\n      -> this job's run is in the recording and valid (the import's last\n         byte check after the publisher returned failed); do not\n         recompute.\n  2|1 / refused|failed / any / run_name_taken_by_another_writer / true /\n      true|false / null\n      -> another writer published this name during the job; use a new\n         name; this job's result is only in its staging store.\n  no report (killed by a signal, BaseException)\n      -> inspect the recording by hand or with validate.\n  2 / no report: argparse usage text on stderr, no JSON\n      -> the command line is invalid; nothing was read or written; fix\n         it.  Only the missing JSON report tells it from a refusal.\n\nNotes: a retry needs a fresh --staging-root per attempt (the staging\ndestination is created exclusively; unchanged means the name is free in\nthe recording). Re-running a job that already succeeded yields\nrun_name_already_present at plan: run validate on the in-recording run\nor keep your own record to tell your earlier success from a foreign run.\nNo report at all (signal, BaseException): inspect by hand or with\nvalidate; a kill after the rename leaves a run marked complete but absent\nfrom consolidated metadata until the next root consolidation, a kill\nduring the copy leaves a hidden .<run>.publish_tmp... directory beside\nthe run. run_name_taken_by_another_writer at compute: this job sealed\nnothing of its own; a staging store at the destination is the other\njob's (a shared --staging-root). Validation checks integrity and\nbindings, not the scientific result; the admission receipt is not\nrecorded in the run.\n"
MATERIALIZE_STEPS = (
    "plan",
    "compute",
    "validate_standalone",
    "import",
    "validate_in_recording",
)
RECORDING_STATE_UNCHANGED = "unchanged"
RECORDING_STATE_RUN_NAME_ALREADY_PRESENT = "run_name_already_present"
RECORDING_STATE_RUN_NAME_SPENT = "run_name_spent"
RECORDING_STATE_RUN_PUBLISHED = "run_published"
RECORDING_STATE_RUN_NAME_TAKEN_BY_ANOTHER_WRITER = "run_name_taken_by_another_writer"
RECORDING_STATE_UNKNOWN = "unknown"
# ``recording_tombstone``: which path wrote a failed-publication tombstone at
# this job's run name, read from the tombstone's recorded failure type.
RECORDING_TOMBSTONE_IMPORT_FAILED = "import_failed_publication"
RECORDING_TOMBSTONE_FINAL_VALIDATION_FAILED = "final_validation_failed"
# Whether the run name is present anywhere in the recording, per state.
_RUN_NAME_IN_RECORDING = {
    RECORDING_STATE_UNCHANGED: False,
    RECORDING_STATE_RUN_NAME_ALREADY_PRESENT: True,
    RECORDING_STATE_RUN_NAME_SPENT: True,
    RECORDING_STATE_RUN_PUBLISHED: True,
    RECORDING_STATE_RUN_NAME_TAKEN_BY_ANOTHER_WRITER: True,
    RECORDING_STATE_UNKNOWN: None,
}
_ADMISSION_RECEIPT_ENVELOPE_FIELDS = frozenset(
    {"schema_id", "schema_version", "payload", "payload_digest"}
)
_ADMISSION_RECEIPT_PAYLOAD_FIELDS = (
    "recording",
    "refined_run",
    "refined_manifest_digest",
    "refined_manifest_payload_digest",
    "refined_manifest_schema_version",
    "source_identity_kind",
    "recipe_profile_id",
    "recipe_profile_version",
    "policy_digest",
    "profile_digest",
    "n_rows",
    "n_frames",
    "output_run",
    "target_run_path",
    "producing_commit",
    "producing_commit_dirty",
)


class RefinedMemberQualityFinalValidationFailure(RuntimeError):
    """``materialize``'s final in-recording validation failed.

    Raised inside the import's guarded activation, so the atomic publisher
    tombstones the run; its class name is the tombstone's ``failure_type``,
    which is how ``recording_tombstone`` tells this path from a failure
    inside the import.
    """


class RefinedMemberQualityMaterializeFailure(Exception):
    """A ``materialize`` step refused or failed; carries what the recording holds.

    ``cause`` is the original refusal or error; ``failed_step`` is one of
    :data:`MATERIALIZE_STEPS`; ``recording_state`` is what an inspection of
    the recording found after the failure
    (:func:`inspect_materialize_recording_state`), and what a caller should
    do:

    - ``unchanged``: the same name may be retried (with a fresh staging
      root if ``staging_store_exists``);
    - ``run_name_already_present``: use a new name;
    - ``run_name_spent``: use a new name;
    - ``run_name_taken_by_another_writer``: use a new name; this job's result
      is only in its staging store;
    - ``run_published``: the run is there, do not recompute;
    - ``unknown``: inspect by hand.

    ``run_name_in_recording`` is derived from that state (true, false, or
    ``None`` for ``unknown``); ``staging_store_exists`` says whether
    ``<staging-root>/<output-run>.zarr`` exists after the failure;
    ``recording_tombstone`` names the path that tombstoned this job's run
    (``import_failed_publication`` or ``final_validation_failed``), or is
    ``None``.  The report is ``refused`` (exit 2) only for a refusal at the
    ``plan`` step, when nothing was computed or written; any later failure is
    ``failed`` (exit 1).
    """

    def __init__(
        self,
        cause: BaseException,
        *,
        failed_step: str,
        recording_state: str,
        recording_state_evidence: Sequence[str],
        staging_store: Path | None,
        staging_store_exists: bool = False,
        recording_tombstone: str | None = None,
    ) -> None:
        super().__init__(str(cause))
        self.cause = cause
        self.failed_step = failed_step
        self.recording_state = recording_state
        self.recording_state_evidence = list(recording_state_evidence)
        self.staging_store = staging_store
        self.staging_store_exists = bool(staging_store_exists)
        self.recording_tombstone = recording_tombstone

    @property
    def run_name_in_recording(self) -> bool | None:
        return _RUN_NAME_IN_RECORDING[self.recording_state]

    @property
    def refused(self) -> bool:
        """A refusal at ``plan`` only: nothing was computed or written."""

        return self.failed_step == "plan" and isinstance(
            self.cause, RefinedMemberQualityRefusal
        )

    def report_fields(self) -> dict[str, Any]:
        error = (
            str(self.cause)
            if self.refused
            else f"{type(self.cause).__name__}: {self.cause}"
        )
        return {
            "error": error,
            "failed_step": self.failed_step,
            "recording_state": self.recording_state,
            "recording_state_evidence": self.recording_state_evidence,
            "recording_tombstone": self.recording_tombstone,
            "run_name_in_recording": self.run_name_in_recording,
            "staging_store": (
                None if self.staging_store is None else str(self.staging_store)
            ),
            "staging_store_exists": self.staging_store_exists,
        }


def materialize_admission_payload(plan: RefinedMemberQualityPlan) -> dict[str, Any]:
    """The fields an admission receipt binds, from one plan (no timestamp)."""

    report = plan.as_report()
    recipe = report["recipe"]
    return {
        "recording": report["recording"],
        "refined_run": report["refined_run"],
        "refined_manifest_digest": report["refined_manifest_digest"],
        "refined_manifest_payload_digest": report["refined_manifest_payload_digest"],
        "refined_manifest_schema_version": report["refined_manifest_schema_version"],
        "source_identity_kind": report["source_identity_kind"],
        "recipe_profile_id": recipe["profile_id"],
        "recipe_profile_version": recipe["profile_version"],
        "policy_digest": recipe["policy_digest"],
        "profile_digest": recipe["profile_digest"],
        "n_rows": report["n_rows"],
        "n_frames": report["n_frames"],
        "output_run": plan.output_run,
        "target_run_path": str(_recording_target_run(plan.recording, plan.output_run)),
        "producing_commit": plan.producing_commit,
        "producing_commit_dirty": plan.producing_commit_dirty,
    }


def build_materialize_admission_receipt(
    plan: RefinedMemberQualityPlan,
) -> dict[str, Any]:
    """Seal one plan's bound fields in the canonical JSON envelope."""

    payload = materialize_admission_payload(plan)
    return {
        "schema_id": MATERIALIZE_ADMISSION_RECEIPT_SCHEMA_ID,
        "schema_version": MATERIALIZE_ADMISSION_RECEIPT_SCHEMA_VERSION,
        "payload": payload,
        "payload_digest": canonical_json_sha256(payload),
    }


def validate_materialize_admission_receipt(value: object) -> dict[str, Any]:
    """Validate one admission envelope (schema, version, own digest, fields)."""

    if not isinstance(value, Mapping) or set(value) != _ADMISSION_RECEIPT_ENVELOPE_FIELDS:
        raise _refuse("Admission receipt envelope fields are not exact.")
    if (
        value["schema_id"] != MATERIALIZE_ADMISSION_RECEIPT_SCHEMA_ID
        or type(value["schema_version"]) is not int
        or value["schema_version"] != MATERIALIZE_ADMISSION_RECEIPT_SCHEMA_VERSION
    ):
        raise _refuse(
            "Admission receipt schema is not "
            f"{MATERIALIZE_ADMISSION_RECEIPT_SCHEMA_ID!r} version "
            f"{MATERIALIZE_ADMISSION_RECEIPT_SCHEMA_VERSION}."
        )
    payload = value["payload"]
    digest = value["payload_digest"]
    if not isinstance(payload, Mapping) or set(payload) != set(
        _ADMISSION_RECEIPT_PAYLOAD_FIELDS
    ):
        raise _refuse("Admission receipt payload fields are not exact.")
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(char not in "0123456789abcdef" for char in digest)
        or digest != canonical_json_sha256(dict(payload))
    ):
        raise _refuse("Admission receipt payload digest differs from its payload.")
    return {
        "schema_id": value["schema_id"],
        "schema_version": value["schema_version"],
        "payload": dict(payload),
        "payload_digest": digest,
    }


def _receipt_path(path: Path, *, recording: Path) -> Path:
    """A receipt path outside the recording and outside every Zarr store."""

    candidate = Path(path).expanduser().absolute()
    resolved = candidate.resolve()
    for item in {candidate, resolved}:
        if _within(item, recording):
            raise _refuse(
                f"The admission receipt must be outside the recording: {candidate}"
            )
        inside_store = _enclosing_zarr_store(item)
        if inside_store is not None:
            raise _refuse(
                f"The admission receipt must not be inside a Zarr store: {inside_store}"
            )
    return candidate


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, item in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key: {key!r}")
        result[key] = item
    return result


def load_materialize_admission_receipt(path: Path) -> dict[str, Any]:
    """Read one admission receipt file strictly and validate it."""

    candidate = Path(path).expanduser()
    if candidate.is_symlink() or not candidate.is_file():
        raise _refuse(f"Admission receipt must be one regular file: {candidate}")
    try:
        value = json.loads(
            candidate.read_text(encoding="utf-8"),
            object_pairs_hook=_reject_duplicate_json_keys,
        )
    except (OSError, UnicodeError, ValueError) as exc:
        raise _refuse(f"Admission receipt is not strict JSON: {candidate} ({exc})") from exc
    return validate_materialize_admission_receipt(value)


def _write_materialize_admission_receipt(
    path: Path, receipt: Mapping[str, Any]
) -> Path:
    """Write the receipt atomically; never replace an existing file.

    Follows the eye-angle materializer's create-only receipt policy.
    """

    if path.is_symlink() or path.exists():
        raise _refuse(f"Refusing to replace admission receipt: {path}")
    try:
        write_json_atomic(path, dict(receipt), overwrite=False)
    except FileExistsError as exc:
        raise _refuse(f"Refusing to replace admission receipt: {path}") from exc
    return path


def _require_receipt_matches_plan(
    receipt: Mapping[str, Any], plan: RefinedMemberQualityPlan
) -> None:
    fresh = materialize_admission_payload(plan)
    bound = receipt["payload"]
    differing = [
        name for name in _ADMISSION_RECEIPT_PAYLOAD_FIELDS if bound[name] != fresh[name]
    ]
    if differing:
        raise _refuse(
            "The admission receipt does not match a fresh plan; differing fields: "
            + ", ".join(differing)
            + "."
        )


def _require_materialize_receipt_flags(
    *, apply: bool, admission_receipt: object, admission_receipt_output: object
) -> None:
    if type(apply) is not bool:
        raise _refuse("apply must be an exact bool.")
    if apply and admission_receipt_output is not None:
        raise _refuse(
            "--write-admission-receipt is available only on the read-only form "
            "(without --apply)."
        )
    if not apply and admission_receipt is not None:
        raise _refuse(
            "--admission-receipt is an apply input; use --write-admission-receipt "
            "on the read-only form."
        )


def _name_presence_or_none(analysis_zarr: Path, output_run: object) -> list[str] | None:
    """Presence of the output run name before this invocation, if checkable."""

    try:
        recording = _require_recording(analysis_zarr)
        name = require_explicit_run_name(output_run, role="Output run")
        return _run_name_presence(recording, name)
    except Exception:  # noqa: BLE001 - the plan reports the reason
        return None


def _staging_destination(staging_root: Path, output_run: object) -> Path | None:
    """``<staging-root>/<output-run>.zarr`` as ``plan`` resolves it, if nameable."""

    try:
        name = require_explicit_run_name(output_run, role="Output run")
        return Path(staging_root).expanduser().resolve() / f"{name}.zarr"
    except Exception:  # noqa: BLE001 - no valid name, no store
        return None


def _short_digest(value: object) -> str:
    return f"{value[:12]}..." if isinstance(value, str) and value else repr(value)


def _quality_run_attributes(recording: Path, run_name: str) -> dict[str, Any] | None:
    """The run group's attributes: direct ``zarr.json``, else consolidated."""

    document_path = _recording_target_run(recording, run_name) / "zarr.json"
    try:
        document = json.loads(document_path.read_text("utf-8"))
        attributes = document.get("attributes")
        if isinstance(attributes, Mapping):
            return dict(attributes)
    except (OSError, ValueError):
        pass
    try:
        view = open_zarr_root(recording, mode="r", use_consolidated=True)
        return dict(view[_recording_run_path(run_name)].attrs)
    except Exception:  # noqa: BLE001 - unreadable is reported by the caller
        return None


def _tombstone_path(attributes: Mapping[str, Any]) -> str | None:
    tombstone = attributes.get(ATOMIC_PUBLICATION_TOMBSTONE_ATTR)
    if not isinstance(tombstone, Mapping):
        return None
    if tombstone.get("failure_type") == RefinedMemberQualityFinalValidationFailure.__name__:
        return RECORDING_TOMBSTONE_FINAL_VALIDATION_FAILED
    return RECORDING_TOMBSTONE_IMPORT_FAILED


def inspect_materialize_recording_state(
    *,
    analysis_zarr: Path,
    refined_run: object,
    output_run: object,
    quality_recipe: str | None,
    quality_recipe_version: int | None,
    present_before: Sequence[str] | None = None,
    own_payload_digest: str | None = None,
    own_publication_owner: str | None = None,
) -> tuple[str, list[str], str | None]:
    """What the recording holds under the output run name, by inspection.

    - ``unchanged``: the name is absent from disk, direct and consolidated
      metadata, or there is no recording store / no valid run name to
      publish under.  The same name may be retried.
    - ``run_name_already_present``: the name was present before this
      invocation started (``present_before``) and is present now; this
      invocation refused before writing.  Use a new name.
    - ``run_name_taken_by_another_writer``: present, not present before (or
      not checkable then), and not this job's run: its manifest payload
      digest differs from the one this job's own compute step sealed
      (``own_payload_digest``; unique per computation) or this job has no
      sealed staging run (its compute step did not return; a staging store
      at the destination may then be another job's), or its
      publication owner differs from the one this job's import stamped
      (``own_publication_owner``, when known).  Use a new name; this job's
      result is only in its staging store.
    - ``run_name_spent``: this job's run is at the name and is not a valid
      published run (the atomic publisher's failed tombstone).  Use a new
      name.
    - ``run_published``: this job's run is at the name and the full
      in-recording validation passes in both metadata views.  The run is
      there; do not recompute.
    - ``unknown``: the recording (or the run's attributes) could not be read
      to check.  Inspect by hand.

    Returns the state, where the name was found (plus what differed), and
    which path tombstoned this job's run (``import_failed_publication``,
    ``final_validation_failed`` or ``None``), read from the tombstone's
    recorded failure type.
    """

    try:
        recording = _require_recording(analysis_zarr)
        name = require_explicit_run_name(output_run, role="Output run")
    except RefinedMemberQualityRefusal:
        return RECORDING_STATE_UNCHANGED, [], None
    try:
        present = _run_name_presence(recording, name)
    except Exception as exc:  # noqa: BLE001 - reported, never guessed
        return RECORDING_STATE_UNKNOWN, [f"presence check failed: {exc}"], None
    if not present:
        return RECORDING_STATE_UNCHANGED, [], None
    if present_before:
        return RECORDING_STATE_RUN_NAME_ALREADY_PRESENT, present, None
    attributes = _quality_run_attributes(recording, name)
    if attributes is None:
        return (
            RECORDING_STATE_UNKNOWN,
            [*present, "the run's attributes could not be read"],
            None,
        )
    manifest = attributes.get(SUBJECT_MASK_QUALITY_RUN_MANIFEST_ATTRIBUTE)
    run_digest = manifest.get("payload_digest") if isinstance(manifest, Mapping) else None
    run_owner = attributes.get(ATOMIC_PUBLICATION_OWNER_ATTR)
    differences: list[str] = []
    if own_payload_digest is None:
        differences.append(
            "this job has no sealed staging run; the run at the name has manifest "
            f"payload digest {_short_digest(run_digest)}"
        )
    elif run_digest != own_payload_digest:
        differences.append(
            f"manifest payload digest {_short_digest(run_digest)} at the name, "
            f"{_short_digest(own_payload_digest)} in this job's staging run"
        )
    if own_publication_owner is not None and run_owner != own_publication_owner:
        differences.append(
            f"publication owner {run_owner!r} at the name, "
            f"{own_publication_owner!r} stamped by this job's import"
        )
    if differences:
        return RECORDING_STATE_RUN_NAME_TAKEN_BY_ANOTHER_WRITER, [
            *present,
            *differences,
        ], None
    tombstone = _tombstone_path(attributes)
    try:
        refined_name = require_explicit_run_name(refined_run, role="Refined run")
        _run, source_manifest, _dimensions, _components = _open_refined_member(
            recording, refined_name
        )
        for consolidated in (False, True):
            _require_valid_quality_run(
                recording,
                name,
                refined_name=refined_name,
                source_manifest=source_manifest,
                quality_recipe=quality_recipe,
                quality_recipe_version=quality_recipe_version,
                use_consolidated=consolidated,
            )
    except Exception:  # noqa: BLE001 - any failure means not a valid run
        return RECORDING_STATE_RUN_NAME_SPENT, present, tombstone
    return RECORDING_STATE_RUN_PUBLISHED, present, tombstone


def materialize_refined_member_quality(
    *,
    analysis_zarr: Path,
    refined_run: str,
    quality_recipe: str,
    quality_recipe_version: int | None,
    output_run: str,
    staging_root: Path,
    scratch_root: Path,
    compute_workers: int = 1,
    source_compute_block_bytes: int = DEFAULT_SOURCE_COMPUTE_BLOCK_BYTES,
    allow_dirty_producer: bool = False,
    copy_backend: str = "python",
    apply: bool = False,
    admission_receipt: Path | None = None,
    admission_receipt_output: Path | None = None,
) -> dict[str, Any]:
    """Plan, or compute, validate and import one quality run into the recording.

    Without ``apply`` it is read-only: the ``plan`` checks plus the import's
    refusal of a run name already in the recording, and optionally writes an
    admission receipt.  With ``apply`` it runs, stopping at the first
    failure: plan; ``apply`` into ``<staging_root>/<output_run>.zarr``;
    ``validate`` of that standalone run; ``import --apply``; ``validate`` in
    the recording.  The staging store is never deleted.  A refusal or failure
    is raised as :class:`RefinedMemberQualityMaterializeFailure` with the step
    and the recording state found by :func:`inspect_materialize_recording_state`.
    """

    started = time.perf_counter()
    present_before = _name_presence_or_none(analysis_zarr, output_run)
    step = "plan"
    staging_store: Path | None = None
    # This job's sealed run: set only once this job's own compute step has
    # returned.  A staging store at the destination before then may be
    # another job's (a shared --staging-root), so ownership is never read
    # back from disk.
    own_payload_digest: str | None = None
    durations: dict[str, float] = {}
    published: dict[str, Any] = {}
    try:
        _require_materialize_receipt_flags(
            apply=apply,
            admission_receipt=admission_receipt,
            admission_receipt_output=admission_receipt_output,
        )
        _require_copy_backend(copy_backend)
        plan = plan_refined_member_quality(
            analysis_zarr=analysis_zarr,
            refined_run=refined_run,
            quality_recipe=quality_recipe,
            quality_recipe_version=quality_recipe_version,
            output_run=output_run,
            output_root=staging_root,
            scratch_root=scratch_root,
            compute_workers=compute_workers,
            source_compute_block_bytes=source_compute_block_bytes,
            allow_dirty_producer=allow_dirty_producer,
        )
        staging_store = plan.destination
        _refuse_existing_run_name(plan.recording, plan.output_run)
        receipt_in = (
            None
            if admission_receipt is None
            else _receipt_path(admission_receipt, recording=plan.recording)
        )
        receipt_out = (
            None
            if admission_receipt_output is None
            else _receipt_path(admission_receipt_output, recording=plan.recording)
        )
        receipt_report: dict[str, Any] | None = None
        if receipt_in is not None:
            receipt = load_materialize_admission_receipt(receipt_in)
            _require_receipt_matches_plan(receipt, plan)
            receipt_report = {
                "mode": "verified",
                "path": str(receipt_in),
                "payload_digest": receipt["payload_digest"],
            }
        target_run = _recording_target_run(plan.recording, plan.output_run)
        if not apply:
            if receipt_out is not None:
                receipt = build_materialize_admission_receipt(plan)
                _write_materialize_admission_receipt(receipt_out, receipt)
                receipt_report = {
                    "mode": "written",
                    "path": str(receipt_out),
                    "payload_digest": receipt["payload_digest"],
                }
            return _report(
                "materialize",
                "planned",
                mutates_recording=False,
                plan=plan.as_report(),
                staging_store=str(plan.destination),
                run_name=plan.output_run,
                run_path=_recording_run_path(plan.output_run),
                target_run_path=str(target_run),
                selector_eligible=False,
                apply_steps=list(MATERIALIZE_STEPS),
                selectors_touched=[],
                registry_touched=False,
                admission_receipt=receipt_report,
            )
        durations["plan"] = time.perf_counter() - started
        step = "compute"
        applied = _apply_planned_quality(plan, started=time.perf_counter())
        sealed_digest = applied["manifest"].get("payload_digest")
        if isinstance(sealed_digest, str) and sealed_digest:
            own_payload_digest = sealed_digest
        durations["compute"] = applied["durations_seconds"]["total"]
        common = dict(
            analysis_zarr=plan.recording,
            refined_run=plan.refined_run,
            output_run=plan.output_run,
            quality_recipe=quality_recipe,
            quality_recipe_version=quality_recipe_version,
        )
        step = "validate_standalone"
        mark = time.perf_counter()
        validate_refined_member_quality(**common, output_root=plan.output_root)
        durations["validate_standalone"] = time.perf_counter() - mark
        step = "import"
        mark = time.perf_counter()

        def final_in_recording_validation(run: Any) -> None:
            # Inside the import's guarded activation (publication lock held,
            # root consolidated, run validated in place in both views): a
            # failure here goes through the publisher's tombstone path.
            nonlocal step
            published["owner"] = run.attrs.get(ATOMIC_PUBLICATION_OWNER_ATTR)
            step = "validate_in_recording"
            started_check = time.perf_counter()
            try:
                published["report"] = validate_refined_member_quality(
                    **common, output_root=None
                )
            except Exception as exc:
                raise RefinedMemberQualityFinalValidationFailure(
                    f"{type(exc).__name__}: {exc}"
                ) from exc
            durations["validate_in_recording"] = time.perf_counter() - started_check
            step = "import"

        imported = _import_refined_member_quality(
            **common,
            output_root=plan.output_root,
            copy_backend=copy_backend,
            in_recording_check=final_in_recording_validation,
        )
        durations["import"] = time.perf_counter() - mark
        in_recording = published["report"]
    except Exception as exc:
        if staging_store is None:
            staging_store = _staging_destination(staging_root, output_run)
        state, evidence, tombstone = inspect_materialize_recording_state(
            analysis_zarr=analysis_zarr,
            refined_run=refined_run,
            output_run=output_run,
            quality_recipe=quality_recipe,
            quality_recipe_version=quality_recipe_version,
            present_before=present_before,
            own_payload_digest=own_payload_digest,
            own_publication_owner=published.get("owner"),
        )
        raise RefinedMemberQualityMaterializeFailure(
            exc,
            failed_step=step,
            recording_state=state,
            recording_state_evidence=evidence,
            staging_store=staging_store,
            staging_store_exists=(
                staging_store is not None
                and (staging_store.exists() or staging_store.is_symlink())
            ),
            recording_tombstone=tombstone,
        ) from exc
    durations["total"] = time.perf_counter() - started
    publication = imported["publication"]
    return _report(
        "materialize",
        "imported",
        mutates_recording=True,
        recording=str(plan.recording),
        refined_run=plan.refined_run,
        refined_run_path=plan.refined_run_path,
        destination=applied["destination"],
        staging_store=str(plan.destination),
        manifest=imported["manifest"],
        recipe=imported["recipe"],
        source_bindings=imported["source_bindings"],
        producer=imported["producer"],
        summary=in_recording["summary"],
        plan=applied["plan"],
        admission_receipt=receipt_report,
        **{
            "import": {
                "run_name": imported["run_name"],
                "run_path": imported["run_path"],
                "target_run_path": imported["target_run_path"],
                "standalone_store": imported["standalone_store"],
                "standalone_content_sha256": imported["standalone_content_sha256"],
                "file_count": imported["file_count"],
                "physical_bytes": imported["physical_bytes"],
                "family_created": imported["family_created"],
                "selector_eligible": imported["selector_eligible"],
                "selectors_touched": imported["selectors_touched"],
                "registry_touched": imported["registry_touched"],
                "publication_owner": imported["publication_owner"],
                "published_at_utc": publication.get("published_at_utc"),
                "direct_consolidated_metadata": imported[
                    "direct_consolidated_metadata"
                ],
            }
        },
        validated_in_recording=in_recording["status"],
        durations_seconds=durations,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    recipe_help = (
        "Registered quality recipe (profile id): "
        + ", ".join(subject_mask_quality_recipe_names())
        + ". Recipes needing extra inputs are refused."
    )

    def common(
        sub: argparse.ArgumentParser,
        *,
        recipe_required: bool,
        output_root_help: str | None = None,
    ) -> None:
        sub.add_argument("--analysis-zarr", required=True, type=Path)
        sub.add_argument(
            "--refined-run",
            required=True,
            help="Exact refined_subject_masks_runs member name (never a selector).",
        )
        sub.add_argument("--quality-recipe", required=recipe_required, help=recipe_help)
        sub.add_argument("--quality-recipe-version", type=int, default=None)
        sub.add_argument("--output-run", required=True)
        sub.add_argument(
            "--output-root",
            required=output_root_help is None,
            type=Path,
            help=output_root_help
            or (
                "Shadow root; the run is written to <output-root>/<output-run>.zarr. "
                f"Conventional root: {DEFAULT_SUBJECT_MASK_QUALITY_SHADOW_ROOT}"
            ),
        )
        sub.add_argument("--json", action="store_true", help="One-line JSON output.")

    apply_help = (
        "Publish the run. The store is created exclusively: a failed or "
        "interrupted apply cannot be retried under the same --output-run; use a "
        "new --output-run (or remove the failed store by hand after inspection)."
    )
    for name in ("plan", "apply"):
        sub = commands.add_parser(
            name,
            help=apply_help if name == "apply" else "Read-only plan; creates nothing.",
            description=apply_help if name == "apply" else None,
        )
        common(sub, recipe_required=True)
        sub.add_argument(
            "--scratch-root",
            required=True,
            type=Path,
            help="Existing node-local scratch directory (/tmp, $TMPDIR, /scratch...).",
        )
        sub.add_argument("--compute-workers", type=int, default=1)
        sub.add_argument(
            "--source-compute-block-bytes",
            type=int,
            default=DEFAULT_SOURCE_COMPUTE_BLOCK_BYTES,
        )
        sub.add_argument(
            "--allow-dirty-producer",
            action="store_true",
            help=(
                "Publish from a dirty tree (tests and development only). Refused by "
                "default; the producing commit and dirty flag are always recorded "
                "in the run provenance."
            ),
        )
    common(
        commands.add_parser(
            "validate",
            help=(
                "Validate the standalone run <output-root>/<output-run>.zarr or, "
                "without --output-root, the run imported into the recording."
            ),
        ),
        recipe_required=False,
        output_root_help=(
            "Shadow root holding <output-run>.zarr. Omit it to validate the run "
            "imported into the recording, subject_mask_quality_runs/<output-run>, "
            "through the recording's consolidated metadata."
        ),
    )
    import_help = (
        "Describe (default; writes nothing) or, with --apply, publish the "
        "validated standalone run <output-root>/<output-run>.zarr into the "
        "recording as the named, selector-ineligible candidate "
        "subject_mask_quality_runs/<output-run>. Only the run group is copied; "
        "no selector, latest, authority or bundle changes. A name already "
        "present in the recording is refused."
    )
    importer = commands.add_parser("import", help=import_help, description=import_help)
    common(importer, recipe_required=False)
    importer.add_argument(
        "--apply", action="store_true", help="Publish; without it nothing is written."
    )
    importer.add_argument(
        "--copy-backend", choices=("python", "rsync"), default="python"
    )
    materialize_help = (
        "One job per input: read-only by default (plan plus every refusal the "
        "import would raise that is known now; optionally write an admission "
        "receipt). With --apply: compute and seal the standalone run in "
        "<staging-root>/<output-run>.zarr, validate it, import it into the "
        "recording and validate it there, stopping at the first failure. The "
        "staging store is never deleted. A refusal (exit 2) is reported only "
        "at plan; later failures exit 1. A failure reports failed_step, "
        "recording_state, run_name_in_recording, staging_store_exists and "
        "recording_tombstone. Use a fresh --staging-root per attempt."
    )
    materializer = commands.add_parser(
        "materialize",
        help=materialize_help,
        description=materialize_help + "\n\n" + MATERIALIZE_OUTCOMES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    materializer.add_argument("--analysis-zarr", required=True, type=Path)
    materializer.add_argument(
        "--refined-run",
        required=True,
        help="Exact refined_subject_masks_runs member name (never a selector).",
    )
    materializer.add_argument("--quality-recipe", required=True, help=recipe_help)
    materializer.add_argument("--quality-recipe-version", type=int, default=None)
    materializer.add_argument("--output-run", required=True)
    materializer.add_argument(
        "--staging-root",
        required=True,
        type=Path,
        help=(
            "Root of the intermediate standalone store "
            "<staging-root>/<output-run>.zarr (the role --output-root has for "
            "apply); kept after the job."
        ),
    )
    materializer.add_argument(
        "--scratch-root",
        required=True,
        type=Path,
        help="Existing node-local scratch directory (/tmp, $TMPDIR, /scratch...).",
    )
    materializer.add_argument("--compute-workers", type=int, default=1)
    materializer.add_argument(
        "--source-compute-block-bytes",
        type=int,
        default=DEFAULT_SOURCE_COMPUTE_BLOCK_BYTES,
    )
    materializer.add_argument(
        "--allow-dirty-producer",
        action="store_true",
        help=(
            "Publish from a dirty tree (tests and development only). Refused by "
            "default; the producing commit and dirty flag are always recorded "
            "in the run provenance."
        ),
    )
    materializer.add_argument(
        "--copy-backend", choices=("python", "rsync"), default="python"
    )
    materializer.add_argument(
        "--apply",
        action="store_true",
        help="Compute, validate and import; without it nothing is written.",
    )
    materializer.add_argument(
        "--write-admission-receipt",
        dest="admission_receipt_output",
        type=Path,
        default=None,
        help=(
            "Read-only form only: write a create-only admission receipt binding "
            "this plan (outside the recording and any Zarr store)."
        ),
    )
    materializer.add_argument(
        "--admission-receipt",
        type=Path,
        default=None,
        help=(
            "With --apply only: refuse unless a fresh plan equals every field "
            "the receipt binds."
        ),
    )
    materializer.add_argument("--json", action="store_true", help="One-line JSON output.")
    return parser


def _materialize_main(args: argparse.Namespace, indent: int | None) -> int:
    if args.apply:
        cap_subject_mask_driver_opencv_threads()
    try:
        result = materialize_refined_member_quality(
            analysis_zarr=args.analysis_zarr,
            refined_run=args.refined_run,
            quality_recipe=args.quality_recipe,
            quality_recipe_version=args.quality_recipe_version,
            output_run=args.output_run,
            staging_root=args.staging_root,
            scratch_root=args.scratch_root,
            compute_workers=args.compute_workers,
            source_compute_block_bytes=args.source_compute_block_bytes,
            allow_dirty_producer=args.allow_dirty_producer,
            copy_backend=args.copy_backend,
            apply=args.apply,
            admission_receipt=args.admission_receipt,
            admission_receipt_output=args.admission_receipt_output,
        )
    except RefinedMemberQualityMaterializeFailure as exc:
        print(
            json.dumps(
                _report(
                    "materialize",
                    "refused" if exc.refused else "failed",
                    **exc.report_fields(),
                ),
                indent=indent,
            ),
            file=sys.stderr,
        )
        return 2 if exc.refused else 1
    print(json.dumps(result, indent=indent, sort_keys=True))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    indent = None if args.json else 2
    if args.command == "materialize":
        return _materialize_main(args, indent)
    common = dict(
        analysis_zarr=args.analysis_zarr,
        refined_run=args.refined_run,
        quality_recipe=args.quality_recipe,
        quality_recipe_version=args.quality_recipe_version,
        output_run=args.output_run,
        output_root=args.output_root,
    )
    try:
        if args.command == "validate":
            result = validate_refined_member_quality(**common)
        elif args.command == "import":
            if args.apply:
                result = import_refined_member_quality(
                    **common, copy_backend=args.copy_backend
                )
            else:
                result = plan_refined_member_quality_import(**common)
        else:
            options = dict(
                common,
                scratch_root=args.scratch_root,
                compute_workers=args.compute_workers,
                source_compute_block_bytes=args.source_compute_block_bytes,
                allow_dirty_producer=args.allow_dirty_producer,
            )
            if args.command == "plan":
                result = _report(
                    "plan",
                    "planned",
                    plan=plan_refined_member_quality(**options).as_report(),
                )
            else:
                cap_subject_mask_driver_opencv_threads()
                result = apply_refined_member_quality(**options)
    except RefinedMemberQualityRefusal as exc:
        print(
            json.dumps(_report(args.command, "refused", error=str(exc)), indent=indent),
            file=sys.stderr,
        )
        return 2
    except (OSError, RuntimeError, ValueError) as exc:
        print(
            json.dumps(
                _report(args.command, "failed", error=f"{type(exc).__name__}: {exc}"),
                indent=indent,
            ),
            file=sys.stderr,
        )
        return 1
    print(json.dumps(result, indent=indent, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "MATERIALIZE_ADMISSION_RECEIPT_SCHEMA_ID",
    "MATERIALIZE_ADMISSION_RECEIPT_SCHEMA_VERSION",
    "MATERIALIZE_STEPS",
    "RECORDING_STATE_RUN_NAME_ALREADY_PRESENT",
    "RECORDING_STATE_RUN_NAME_SPENT",
    "RECORDING_STATE_RUN_NAME_TAKEN_BY_ANOTHER_WRITER",
    "RECORDING_STATE_RUN_PUBLISHED",
    "RECORDING_STATE_UNCHANGED",
    "RECORDING_STATE_UNKNOWN",
    "RECORDING_TOMBSTONE_FINAL_VALIDATION_FAILED",
    "RECORDING_TOMBSTONE_IMPORT_FAILED",
    "RefinedMemberQualityFinalValidationFailure",
    "RefinedMemberQualityMaterializeFailure",
    "RefinedMemberQualityPlan",
    "RefinedMemberQualityRefusal",
    "apply_refined_member_quality",
    "build_materialize_admission_receipt",
    "build_parser",
    "build_quality_run_provenance",
    "import_refined_member_quality",
    "inspect_materialize_recording_state",
    "load_materialize_admission_receipt",
    "main",
    "materialize_admission_payload",
    "materialize_refined_member_quality",
    "plan_refined_member_quality",
    "plan_refined_member_quality_import",
    "quality_run_producer",
    "require_clean_quality_producer",
    "require_explicit_run_name",
    "resolve_driver_recipe",
    "summarize_quality_run",
    "validate_materialize_admission_receipt",
    "validate_refined_member_quality",
]
