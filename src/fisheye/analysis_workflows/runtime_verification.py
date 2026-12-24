"""Full-strength runtime verification for workflow-produced artifacts.

Metadata-only availability remains the planning boundary. After a command
returns successfully, this module reopens the exact output through the normal
scientific authority resolver and any profile-specific physical validator.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fisheye.analysis.eye_angle_analysis import (
    EYE_ANGLE_METHOD_VERSION_V7,
    v7_ellipse_eye_geometry_run_from_attrs,
    v7_ellipse_source_authority_from_attrs,
    validate_eye_angle_persisted_contract_manifests,
)
from fisheye.analysis.eye_angle_io import (
    resolve_completed_ineligible_eye_angle_run,
    resolve_eye_angle_run,
)
from fisheye.analysis.eye_angle_schema import validate_eye_angle_compact_run
from fisheye.analysis.subject_shape_io import resolve_canonical_subject_shape_run
from fisheye.analysis.subject_shape_storage import (
    SUBJECT_SHAPE_ACCESS_AWARE_CANDIDATE_PROFILE_ID,
    is_subject_shape_access_aware_storage,
    validate_subject_shape_access_aware_storage,
    validate_subject_shape_direct_consolidated_storage,
)
from fisheye.analysis.swim_bout_io import (
    load_default_swim_bout_tables,
    load_exact_selector_ineligible_default_swim_bout_tables,
)
from fisheye.analysis.track_kinematics import (
    load_bound_track_motion_run,
    load_completed_ineligible_bound_track_motion_run,
)
from fisheye.analysis.track_kinematics_io import (
    TRACK_KINEMATICS_PUBLICATION_PROFILE_ATTR,
    TRACK_KINEMATICS_PUBLICATION_PROFILE_SELECTOR_INELIGIBLE_CANARY_V1,
)
from fisheye.registry.stage_catalog import canonical_stage_id
from fisheye.shared.subject_shape_coordinate_publication import (
    SUBJECT_SHAPE_PAYLOAD_INTEGRITY_RECEIPT_ATTR,
    SUBJECT_SHAPE_ACCESS_AWARE_SUPPORTED_PROFILE_ID,
    SUBJECT_SHAPE_BUNDLE_ID_ATTR,
    SUBJECT_SHAPE_BUNDLE_SOURCE_KIND,
    SUBJECT_SHAPE_PUBLICATION_OWNER_ATTR,
    SUBJECT_SHAPE_SOURCE_KIND_ATTR,
    SUBJECT_SHAPE_STORAGE_PROFILE_ID_ATTR,
    SealedSubjectShapePublicationMetadataProof,
    load_completed_ineligible_subject_shape_coordinate_publication,
    validate_sealed_subject_shape_publication_metadata,
)
from fisheye.shared.eye_geometry_run_contract import eye_geometry_run_path
from fisheye.shared.eye_geometry_source import (
    EYE_GEOMETRY_STAGE_SUBJECT_SHAPE,
    EYE_GEOMETRY_STAGED_SUBJECT_SHAPE_AUTHORITY_SCOPE,
    validate_live_eye_geometry_run_authority,
    validate_staged_subject_shape_eye_geometry_authority,
)
from fisheye.shared.zarr_io import open_zarr_root
from fisheye.shared.zarr.subject_mask_quality_verdicts import (
    QUALITY_STORE_RECORDING_ARCHIVE,
    SubjectMaskQualityRunMissingError,
    validate_live_subject_mask_quality_eye_verdict_record,
)
from fisheye.shared.tail_coordinate_publication import (
    load_completed_ineligible_tail_kinematics_coordinate_publication,
    load_tail_kinematics_coordinate_publication,
)

from .availability import (
    PROVIDER_TRACK_KINEMATICS_RUN_PATTERN,
    PROVIDER_TRACK_KINEMATICS_SELECTOR_NAMES,
    StageAvailability,
    discover_stage_availability,
)
from .execution_profiles import (
    PRODUCTION_EXECUTION_PROFILE_ID,
    WorkflowExecutionProfile,
    resolve_workflow_execution_profile,
)
from .provider_swim_bout_binding import (
    PROVIDER_SWIM_BOUT_VALIDATION_PROFILE_CURRENT_STRICT_V1,
    provider_swim_bout_content_sha256,
    validate_provider_swim_bout_binding,
)
from .provider_track_motion_source_handle import (
    load_provider_track_motion_source_handle,
)
from .tracking_source_handle import load_tracking_source_handle


@dataclass
class RuntimeVerificationSession:
    """Process-local cache for one immutable pre-execution admission pass."""

    zarr_path: Path
    _root: Any = field(default=None, init=False, repr=False)
    subject_shape_metadata_proofs: dict[
        str, SealedSubjectShapePublicationMetadataProof
    ] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        self.zarr_path = Path(self.zarr_path).expanduser().resolve()

    def open_root(self, zarr_path: Path) -> Any:
        archive = Path(zarr_path).expanduser().resolve()
        if archive != self.zarr_path:
            raise ValueError("Runtime verification session cannot cross archives.")
        if self._root is None:
            self._root = open_zarr_root(archive, mode="r")
        return self._root


RuntimeStageVerifier = Callable[
    [
        Path,
        StageAvailability,
        Mapping[str, str],
        RuntimeVerificationSession | None,
        WorkflowExecutionProfile,
    ],
    StageAvailability,
]


def _verify_subject_shape(
    zarr_path: Path,
    availability: StageAvailability,
    dependency_runs: Mapping[str, str],
    session: RuntimeVerificationSession | None,
    execution_profile: WorkflowExecutionProfile,
) -> StageAvailability:
    run_name = availability.run_name
    if not availability.available or not isinstance(run_name, str):
        return availability
    try:
        root = (
            session.open_root(zarr_path)
            if session is not None
            else open_zarr_root(zarr_path, mode="r")
        )
        run_path = f"analysis/subject_shape_runs/{run_name}"
        run = root.get(run_path)
        if run is None:
            raise ValueError("Subject-shape publication is missing.")
        expected_selector_eligible = execution_profile.expected_selector_eligible
        if SUBJECT_SHAPE_PAYLOAD_INTEGRITY_RECEIPT_ATTR in run.attrs:
            publication_owner = run.attrs.get(SUBJECT_SHAPE_PUBLICATION_OWNER_ATTR)
            if not isinstance(publication_owner, str) or not publication_owner:
                raise ValueError("Subject-shape publication lacks its immutable owner.")
            metadata_proof = validate_sealed_subject_shape_publication_metadata(
                root,
                run_path,
                expected_selector_eligible=expected_selector_eligible,
                expected_publication_owner=publication_owner,
            )
            if (
                metadata_proof.run_path != run_path
                or metadata_proof.selector_eligible is not expected_selector_eligible
                or metadata_proof.publication_owner != publication_owner
            ):
                raise ValueError(
                    "Subject-shape metadata resolver returned another publication."
                )
            if session is not None:
                session.subject_shape_metadata_proofs[run_name] = metadata_proof
            if expected_selector_eligible:
                resolve_canonical_subject_shape_run(root, run_name)
            else:
                load_completed_ineligible_subject_shape_coordinate_publication(
                    root,
                    run_path,
                    expected_publication_owner=publication_owner,
                )
        else:
            # Compatibility for publications predating sealed payload receipts.
            # The full scientific resolver remains fail-closed, albeit slower.
            if not expected_selector_eligible:
                raise ValueError(
                    "Selector-ineligible subject shape requires sealed payload receipts."
                )
            run, resolved, resolved_path, publication = (
                resolve_canonical_subject_shape_run(root, run_name)
            )
            if (
                resolved != run_name
                or resolved_path != run_path
                or publication.run_path != run_path
                or publication.selector_eligible is not True
            ):
                raise ValueError(
                    "Subject-shape resolver returned another run or lifecycle state."
                )
        storage_profile_id = run.attrs.get(SUBJECT_SHAPE_STORAGE_PROFILE_ID_ATTR)
        source_authority = dependency_runs.get("refined_subject_masks")
        if isinstance(source_authority, str) and source_authority.startswith("bundle/"):
            bundle_id = source_authority.removeprefix("bundle/")
            if not bundle_id or "/" in bundle_id:
                raise ValueError("Subject-shape bundle dependency is malformed.")
            if (
                run.attrs.get(SUBJECT_SHAPE_SOURCE_KIND_ATTR)
                != SUBJECT_SHAPE_BUNDLE_SOURCE_KIND
                or run.attrs.get(SUBJECT_SHAPE_BUNDLE_ID_ATTR) != bundle_id
            ):
                raise ValueError(
                    "Subject-shape publication does not match the planned bundle "
                    "authority and supported storage profile."
                )
        elif isinstance(source_authority, str) and source_authority:
            if run.attrs.get("source_refined_subject_masks_run") != source_authority:
                raise ValueError(
                    "Subject-shape publication does not match the planned "
                    "refined-mask authority."
                )
        if storage_profile_id is not None:
            profile_id = str(storage_profile_id)
            if not is_subject_shape_access_aware_storage(profile_id):
                raise ValueError(
                    f"Unsupported subject-shape storage profile {profile_id!r}."
                )
            if expected_selector_eligible:
                errors = validate_subject_shape_direct_consolidated_storage(
                    zarr_path,
                    run_path=run_path,
                    phase="bound",
                    expected_profile_id=profile_id,
                )
            else:
                # Exact-path candidate consumption already opened the immutable
                # consolidated generation above and validated its sealed payload
                # and live metadata.  Reopening both archive views here reparses
                # the archive-wide consolidated catalog and proves no additional
                # candidate lifecycle fact.  Validate the physical storage plan
                # against the same consolidated run instead.
                errors = validate_subject_shape_access_aware_storage(
                    run,
                    phase="bound",
                    expected_profile_id=profile_id,
                )
            if errors:
                raise ValueError(
                    "Subject-shape storage validation failed: " + "; ".join(errors)
                )
            expected_storage_profile = (
                SUBJECT_SHAPE_ACCESS_AWARE_SUPPORTED_PROFILE_ID
                if expected_selector_eligible
                else SUBJECT_SHAPE_ACCESS_AWARE_CANDIDATE_PROFILE_ID
            )
            if profile_id != expected_storage_profile:
                raise ValueError(
                    "Subject-shape storage profile does not match its execution "
                    f"lifecycle: {profile_id!r} != {expected_storage_profile!r}."
                )
    except Exception as exc:
        return StageAvailability(
            stage_id=availability.stage_id,
            available=False,
            artifact_path=availability.artifact_path,
            run_name=run_name,
            reason=(
                "strict subject-shape authority verification failed: "
                f"{type(exc).__name__}: {exc}"
            ),
            completion_status=availability.completion_status,
        )
    return StageAvailability(
        stage_id=availability.stage_id,
        available=True,
        artifact_path=run_path,
        run_name=run_name,
        reason="strict canonical subject-shape authority is available",
        completion_status=availability.completion_status,
    )


def _verify_v7_eye_geometry_source(root: Any, attrs: Mapping[str, Any]) -> None:
    """Require a v7 run's sealed eye-geometry source to be the live sealed run.

    Metadata level, like the subject-shape re-check (``verify_payload=False``):
    no array contents are read.  Checked: the ``ellipse_source`` fields copied
    from its sealed eye-geometry authority equal that authority; the
    eye-geometry run exists (a missing one is refused, as a missing
    subject-shape publication is); the live run passes the contract
    validator's attribute and array-metadata checks (complete,
    selector-ineligible, closed group/array/attr inventories, dtypes, shapes,
    fill values and layout, pre-release forms refused by name, scientific
    identity, execution and manifest records reproduce their stored digests,
    the manifest's non-content fields match the run, recipe, pixel provider,
    the refined source binding against the refined run's attributes, the
    pixel binding's own consistency, the row-identity contract digest); and
    the authority rebuilt from those attributes equals the sealed one.
    Not checked: that the arrays' bytes still match their recorded content
    digests, the row-identity key values and carried row arrays, the pixel
    digest scopes re-traced from the source runs, and the per-row values.
    v7 consumed the arrays at apply, where the full validation ran; run the
    eye-geometry ``validate`` command to re-check the bytes.
    """

    authority = v7_ellipse_source_authority_from_attrs(attrs)
    run_path = eye_geometry_run_path(str(authority["source_eye_geometry_run"]))
    if root.get(run_path) is None:
        raise ValueError(
            f"{EYE_ANGLE_METHOD_VERSION_V7} sealed eye-geometry source {run_path} is "
            "missing from the archive."
        )
    try:
        validate_live_eye_geometry_run_authority(root, authority, verify_payload=False)
    except ValueError as exc:
        raise ValueError(
            f"{EYE_ANGLE_METHOD_VERSION_V7} sealed eye-geometry source {run_path} is "
            f"not current against the archive: {exc}"
        ) from exc


def _verify_mask_quality_source(root: Any, attrs: Mapping[str, Any]) -> None:
    """Require a gated v6/v7 run's sealed eye-mask quality run to be the live run.

    Metadata level, like the eye-geometry re-check: no array contents are
    read (see ``validate_live_subject_mask_quality_eye_verdict_record`` for
    exactly what is checked).  The run is found where the sealed record says:
    in this recording, or in the separate quality store at the absolute path
    the record seals.  That path is the store the gated run is bound to; a
    store that was deleted or moved is refused, not searched for.  Importing
    the quality run into the recording is the intended route.  Not checked:
    the quality arrays' bytes against their recorded digests (the full
    admission or the quality driver's ``validate`` re-hashes them).  Ungated
    runs carry no ``mask_quality`` source contract and are not affected.
    """

    method = attrs.get("method_version")
    record = attrs["eye_angle_source_contracts"]["mask_quality"]["quality_run"]
    run_path = record.get("run_path") if isinstance(record, Mapping) else None
    store = record.get("quality_store") if isinstance(record, Mapping) else None
    where = (
        f"{run_path}"
        if store == QUALITY_STORE_RECORDING_ARCHIVE
        else f"{run_path} in quality store {store}"
    )
    try:
        validate_live_subject_mask_quality_eye_verdict_record(root, record)
    except SubjectMaskQualityRunMissingError as exc:
        detail = str(exc).rstrip(".")
        raise ValueError(
            f"{method} sealed eye-mask quality run {where} is missing: {detail}."
        ) from exc
    except ValueError as exc:
        detail = str(exc).rstrip(".")
        raise ValueError(
            f"{method} sealed eye-mask quality run {where} is not current: {detail}."
        ) from exc


def _expected_subject_shape_selector_eligibility(
    attrs: Mapping[str, Any],
    source_authority: Mapping[str, Any],
    execution_profile: WorkflowExecutionProfile,
) -> bool:
    """The subject-shape lifecycle an eye-angle run is re-checked against.

    Under the production profile it is selector eligible, as for every stage.
    Under the selector-ineligible canary profile it is the lifecycle the run
    sealed when it read the subject shape: a candidate authority (with
    ``candidate_admission``) sealed a selector-ineligible candidate; a
    canonical authority sealed a selector-eligible publication (its builder
    requires ``stage_selector_eligible`` true, and that attribute is among
    the sealed ``source_contract_attrs``).  The canonical case is admitted
    only for runs that are selector-ineligible by construction
    (``eye_angle_analysis.v7`` and mask-quality-gated runs), whose candidate
    status says nothing about the subject shape they read; any other
    canary eye-angle run over a selector-eligible subject shape is refused
    by name.  The digest-bound authority, the live subject-shape attributes
    and the sealed publication metadata are then validated against this
    lifecycle by ``validate_staged_subject_shape_eye_geometry_authority``, so
    a subject shape whose lifecycle changed since the seal is refused.
    The eye-angle run itself is resolved by the profile's lifecycle as
    before: a candidate never verifies under the production profile.
    """

    if execution_profile.expected_selector_eligible:
        return True
    contract_attrs = source_authority.get("source_contract_attrs")
    sealed_selector_eligible = (
        source_authority.get("authority_scope")
        == EYE_GEOMETRY_STAGED_SUBJECT_SHAPE_AUTHORITY_SCOPE
        and "candidate_admission" not in source_authority
        and isinstance(contract_attrs, Mapping)
        and contract_attrs.get("stage_selector_eligible") is True
    )
    if not sealed_selector_eligible:
        return False
    source_contracts = attrs.get("eye_angle_source_contracts")
    ineligible_by_construction = attrs.get(
        "method_version"
    ) == EYE_ANGLE_METHOD_VERSION_V7 or (
        isinstance(source_contracts, Mapping) and "mask_quality" in source_contracts
    )
    if not ineligible_by_construction:
        raise ValueError(
            f"Eye-angle candidate ({attrs.get('method_version')}) sealed a "
            "selector-eligible subject-shape publication; selector-ineligible "
            "verification over a selector-eligible subject shape is supported only "
            f"for {EYE_ANGLE_METHOD_VERSION_V7} and mask-quality-gated runs, which "
            "are selector-ineligible by construction."
        )
    return True


def _verify_eye_angles(
    zarr_path: Path,
    availability: StageAvailability,
    dependency_runs: Mapping[str, str],
    session: RuntimeVerificationSession | None,
    execution_profile: WorkflowExecutionProfile,
) -> StageAvailability:
    run_name = availability.run_name
    if not availability.available or not isinstance(run_name, str):
        return availability
    try:
        source_subject_shape_run = dependency_runs.get("subject_shape")
        if (
            not isinstance(source_subject_shape_run, str)
            or not source_subject_shape_run
        ):
            raise ValueError(
                "Eye-angle verification requires its exact subject-shape authority."
            )
        root = (
            session.open_root(zarr_path)
            if session is not None
            else open_zarr_root(zarr_path, mode="r")
        )
        if execution_profile.expected_selector_eligible:
            run, resolved, run_path = resolve_eye_angle_run(root, run_name)
        else:
            run, resolved, run_path = resolve_completed_ineligible_eye_angle_run(
                root,
                run_name,
            )
        if resolved != run_name or run_path != f"analysis/eye_angle_runs/{run_name}":
            raise ValueError("Eye-angle resolver returned another run.")

        schema_issues = validate_eye_angle_compact_run(run)
        if schema_issues:
            summary = "; ".join(
                f"{issue.code}:{issue.path}:{issue.message}" for issue in schema_issues
            )
            raise ValueError(f"eye-angle payload contract failed: {summary}")
        attrs = dict(run.attrs)
        manifest_errors = validate_eye_angle_persisted_contract_manifests(attrs)
        if manifest_errors:
            raise ValueError(
                "eye-angle executable contract failed: " + "; ".join(manifest_errors)
            )
        if attrs.get("method_version") == EYE_ANGLE_METHOD_VERSION_V7:
            # v7: the flat eye-geometry attrs name the eye-geometry run sealed
            # in ellipse_source (refusing the pre-release form that named the
            # subject-shape run); the body frame stays the planned subject shape.
            v7_ellipse_eye_geometry_run_from_attrs(attrs)
            if attrs.get("source_subject_shape_run") != source_subject_shape_run:
                raise ValueError(
                    "Eye-angle publication does not match the planned subject-shape "
                    "authority."
                )
        elif (
            attrs.get("source_eye_geometry_stage") != EYE_GEOMETRY_STAGE_SUBJECT_SHAPE
            or attrs.get("source_eye_geometry_run") != source_subject_shape_run
            or attrs.get("source_subject_shape_run") != source_subject_shape_run
        ):
            raise ValueError(
                "Eye-angle publication does not match the planned subject-shape "
                "authority."
            )

        source_contracts = attrs.get("eye_angle_source_contracts")
        if not isinstance(source_contracts, Mapping):
            raise ValueError("Eye-angle source contracts are absent or malformed.")
        eye_geometry = source_contracts.get("eye_geometry")
        expected_source_path = (
            f"{EYE_GEOMETRY_STAGE_SUBJECT_SHAPE}/{source_subject_shape_run}"
        )
        if (
            not isinstance(eye_geometry, Mapping)
            or eye_geometry.get("available") is not True
            or eye_geometry.get("path") != expected_source_path
            or eye_geometry.get("stage_group") != EYE_GEOMETRY_STAGE_SUBJECT_SHAPE
            or eye_geometry.get("run_name") != source_subject_shape_run
            or eye_geometry.get("source_subject_shape_run") != source_subject_shape_run
        ):
            raise ValueError(
                "Eye-angle geometry source contract names another subject-shape run."
            )
        source_authority = eye_geometry.get("source_authority")
        if not isinstance(source_authority, Mapping):
            raise ValueError(
                "Eye-angle geometry source contract lacks its staged authority."
            )
        expected_subject_shape_eligible = (
            _expected_subject_shape_selector_eligibility(
                attrs, source_authority, execution_profile
            )
        )
        try:
            validate_staged_subject_shape_eye_geometry_authority(
                root,
                run_name=source_subject_shape_run,
                authority=source_authority,
                verify_payload=False,
                expected_selector_eligible=expected_subject_shape_eligible,
                publication_metadata_proof=(
                    session.subject_shape_metadata_proofs.get(source_subject_shape_run)
                    if session is not None
                    else None
                ),
            )
        except ValueError as exc:
            if (
                expected_subject_shape_eligible
                is execution_profile.expected_selector_eligible
            ):
                raise
            raise ValueError(
                f"Subject shape {source_subject_shape_run!r}: the selector-ineligible "
                "eye-angle candidate sealed it as a selector-eligible publication, "
                f"and it does not verify as one: {exc}"
            ) from exc
        if attrs.get("method_version") == EYE_ANGLE_METHOD_VERSION_V7:
            _verify_v7_eye_geometry_source(root, attrs)
        if "mask_quality" in source_contracts:
            _verify_mask_quality_source(root, attrs)
    except Exception as exc:
        return StageAvailability(
            stage_id=availability.stage_id,
            available=False,
            artifact_path=availability.artifact_path,
            run_name=run_name,
            reason=(
                "strict eye-angle authority verification failed: "
                f"{type(exc).__name__}: {exc}"
            ),
            completion_status=availability.completion_status,
        )
    return StageAvailability(
        stage_id=availability.stage_id,
        available=True,
        artifact_path=run_path,
        run_name=run_name,
        reason="strict dependency-bound eye-angle authority is available",
        completion_status=availability.completion_status,
    )


def _verified_result(
    availability: StageAvailability,
    *,
    reason: str,
) -> StageAvailability:
    return StageAvailability(
        stage_id=availability.stage_id,
        available=True,
        artifact_path=availability.artifact_path,
        run_name=availability.run_name,
        reason=reason,
        completion_status=availability.completion_status,
    )


def _failed_result(
    availability: StageAvailability,
    *,
    label: str,
    exc: Exception,
) -> StageAvailability:
    return StageAvailability(
        stage_id=availability.stage_id,
        available=False,
        artifact_path=availability.artifact_path,
        run_name=availability.run_name,
        reason=(
            f"strict {label} authority verification failed: "
            f"{type(exc).__name__}: {exc}"
        ),
        completion_status=availability.completion_status,
    )


def _verify_tracks(
    zarr_path: Path,
    availability: StageAvailability,
    dependency_runs: Mapping[str, str],
    session: RuntimeVerificationSession | None,
    execution_profile: WorkflowExecutionProfile,
) -> StageAvailability:
    del dependency_runs, session
    if not availability.available or not availability.artifact_path:
        return availability
    try:
        handle = load_tracking_source_handle(
            zarr_path,
            availability.artifact_path,
            expected_selector_eligible=(execution_profile.expected_selector_eligible),
            use_consolidated=True,
        )
        handle.assert_verified()
    except Exception as exc:
        return _failed_result(availability, label="tracking", exc=exc)
    return _verified_result(
        availability,
        reason="strict manifest-bound tracking authority is available",
    )


def _verify_track_kinematics(
    zarr_path: Path,
    availability: StageAvailability,
    dependency_runs: Mapping[str, str],
    session: RuntimeVerificationSession | None,
    execution_profile: WorkflowExecutionProfile,
) -> StageAvailability:
    if not availability.available or not availability.artifact_path:
        return availability
    if availability.artifact_path.startswith(
        "analysis/track_kinematics_runs/provider/"
    ):
        try:
            if dependency_runs:
                raise ValueError(
                    "Provider motion is a sealed supplier; its upstream lineage "
                    "must not be separately selected by this workflow."
                )
            provider = load_provider_track_motion_source_handle(
                zarr_path,
                availability.artifact_path,
                use_consolidated=True,
                require_authoritative_timing=True,
            )
            provider.assert_verified()
        except Exception as exc:
            return _failed_result(
                availability,
                label="provider-motion",
                exc=exc,
            )
        return _verified_result(
            availability,
            reason=(
                "strict exact selector-ineligible provider-motion supplier is available"
            ),
        )
    try:
        root = (
            session.open_root(zarr_path)
            if session is not None
            else open_zarr_root(zarr_path, mode="r")
        )
        run = root[availability.artifact_path]
        if execution_profile.expected_selector_eligible:
            bound = load_bound_track_motion_run(root, run)
        else:
            if (
                run.attrs.get(TRACK_KINEMATICS_PUBLICATION_PROFILE_ATTR)
                != TRACK_KINEMATICS_PUBLICATION_PROFILE_SELECTOR_INELIGIBLE_CANARY_V1
            ):
                raise ValueError("Track motion lacks its explicit canary profile.")
            bound = load_completed_ineligible_bound_track_motion_run(root, run)
        bound.assert_verified()
        # Compare the already validated derivation, not another selector lookup.
        # A reused authority may close its branch without separately selected
        # ancestors; only dependencies actually resolved by this plan constrain it.
        sources = bound.manifest["run_derivation"]["record"]["source_refs"]
        for dependency, source_field in (
            ("tracks", "source_tracking_path"),
            ("refined_keypoints", "source_keypoint_path"),
        ):
            if dependency not in dependency_runs:
                continue
            source_path = sources.get(source_field)
            if not isinstance(source_path, str):
                raise ValueError(
                    f"Track-motion publication lacks its {dependency!r} source binding."
                )
            family, _, name = source_path.partition("/")
            # Availability encodes refined selections as refined/<run>, raw
            # keypoints and tracks as <run>. Exact root-relative paths are also
            # unambiguous, but raw/refined runs with the same leaf are distinct.
            source_run = (
                f"refined/{name}" if family == "refined_keypoints_runs" else name
            )
            if dependency_runs[dependency] not in (source_run, source_path):
                raise ValueError(
                    f"Track-motion source {dependency!r} {source_path!r} differs "
                    f"from the plan selection {dependency_runs[dependency]!r}."
                )
    except Exception as exc:
        return _failed_result(availability, label="track-motion", exc=exc)
    return _verified_result(
        availability,
        reason="strict full-motion publication authority is available",
    )


def _verify_swim_bouts(
    zarr_path: Path,
    availability: StageAvailability,
    dependency_runs: Mapping[str, str],
    session: RuntimeVerificationSession | None,
    execution_profile: WorkflowExecutionProfile,
) -> StageAvailability:
    run_name = availability.run_name
    if not availability.available or not isinstance(run_name, str):
        return availability
    expected_track = dependency_runs.get("track_kinematics")
    if not isinstance(expected_track, str) or not expected_track:
        return _failed_result(
            availability,
            label="swim-bout",
            exc=ValueError("Swim-bout verification requires exact track motion."),
        )
    if expected_track.startswith("provider/"):
        provider_run = expected_track.removeprefix("provider/")
        if (
            PROVIDER_TRACK_KINEMATICS_RUN_PATTERN.fullmatch(provider_run) is None
            or provider_run in PROVIDER_TRACK_KINEMATICS_SELECTOR_NAMES
            or execution_profile.expected_selector_eligible is not False
        ):
            return _failed_result(
                availability,
                label="provider-motion-bound swim-bout",
                exc=ValueError(
                    "Provider swim-bout verification requires one exact "
                    "selector-ineligible provider-motion run."
                ),
            )
        try:
            consolidated_root = open_zarr_root(
                zarr_path,
                mode="r",
                use_consolidated=True,
            )
            direct_root = open_zarr_root(
                zarr_path,
                mode="r",
                use_consolidated=False,
            )
            tables = load_exact_selector_ineligible_default_swim_bout_tables(
                consolidated_root,
                run_name=run_name,
            )
            direct_tables = load_exact_selector_ineligible_default_swim_bout_tables(
                direct_root,
                run_name=run_name,
            )
            provider = load_provider_track_motion_source_handle(
                zarr_path,
                f"analysis/track_kinematics_runs/provider/{provider_run}",
                use_consolidated=True,
                require_authoritative_timing=True,
            )
            binding, _lineage, _frames = validate_provider_swim_bout_binding(
                tables,
                provider=provider,
                track_id=0,
                recording_root=consolidated_root,
                validation_profile=(
                    PROVIDER_SWIM_BOUT_VALIDATION_PROFILE_CURRENT_STRICT_V1
                ),
            )
            direct_binding, _direct_lineage, _direct_frames = (
                validate_provider_swim_bout_binding(
                    direct_tables,
                    provider=provider,
                    track_id=0,
                    recording_root=direct_root,
                    validation_profile=(
                        PROVIDER_SWIM_BOUT_VALIDATION_PROFILE_CURRENT_STRICT_V1
                    ),
                )
            )
            if binding != direct_binding or provider_swim_bout_content_sha256(
                tables
            ) != provider_swim_bout_content_sha256(direct_tables):
                raise ValueError(
                    "Swim-bout direct metadata differs from its published "
                    "consolidated generation."
                )
        except Exception as exc:
            return _failed_result(
                availability,
                label="provider-motion-bound swim-bout",
                exc=exc,
            )
        return _verified_result(
            availability,
            reason=(
                "strict exact provider-motion-bound swim-bout authority is available"
            ),
        )

    try:
        root = (
            session.open_root(zarr_path)
            if session is not None
            else open_zarr_root(zarr_path, mode="r")
        )
        tables = (
            load_default_swim_bout_tables(root, run_name=run_name)
            if execution_profile.expected_selector_eligible
            else load_exact_selector_ineligible_default_swim_bout_tables(
                root,
                run_name=run_name,
            )
        )
        attrs = tables.run_attrs
        if attrs.get("source_track_kinematics_run") != expected_track:
            raise ValueError("Swim-bout source track-motion run differs from the plan.")
        if not execution_profile.expected_selector_eligible and (
            attrs.get("source_track_kinematics_publication_profile_id")
            != TRACK_KINEMATICS_PUBLICATION_PROFILE_SELECTOR_INELIGIBLE_CANARY_V1
        ):
            raise ValueError(
                "Swim-bout candidate did not consume candidate track motion."
            )
    except Exception as exc:
        return _failed_result(availability, label="swim-bout", exc=exc)
    return _verified_result(
        availability,
        reason="strict dependency-bound swim-bout authority is available",
    )


def _verify_tail_kinematics(
    zarr_path: Path,
    availability: StageAvailability,
    dependency_runs: Mapping[str, str],
    session: RuntimeVerificationSession | None,
    execution_profile: WorkflowExecutionProfile,
) -> StageAvailability:
    if not availability.available or not availability.artifact_path:
        return availability
    try:
        root = (
            session.open_root(zarr_path)
            if session is not None
            else open_zarr_root(zarr_path, mode="r")
        )
        if execution_profile.expected_selector_eligible:
            bound = load_tail_kinematics_coordinate_publication(
                root,
                availability.artifact_path,
            )
        else:
            bound = load_completed_ineligible_tail_kinematics_coordinate_publication(
                root,
                availability.artifact_path,
            )
        expected_shape = dependency_runs.get("subject_shape")
        if not isinstance(expected_shape, str) or not expected_shape:
            raise ValueError("Tail verification requires exact subject shape.")
        if bound.source.run_path != f"analysis/subject_shape_runs/{expected_shape}":
            raise ValueError("Tail source subject-shape run differs from the plan.")
    except Exception as exc:
        return _failed_result(availability, label="tail-kinematics", exc=exc)
    return _verified_result(
        availability,
        reason="strict dependency-bound tail-kinematics authority is available",
    )


_RUNTIME_STAGE_VERIFIERS: Mapping[str, RuntimeStageVerifier] = {
    "tracks": _verify_tracks,
    "track_kinematics": _verify_track_kinematics,
    "swim_bouts": _verify_swim_bouts,
    "eye_angles": _verify_eye_angles,
    "subject_shape": _verify_subject_shape,
    "tail_kinematics": _verify_tail_kinematics,
}


def verify_persisted_stage_output(
    zarr_path: str | Path,
    stage_id: str,
    *,
    requested_run: str,
    dependency_runs: Mapping[str, str],
    session: RuntimeVerificationSession | None = None,
    run_scope: str | None = None,
    execution_profile_id: str = PRODUCTION_EXECUTION_PROFILE_ID,
) -> StageAvailability:
    """Verify one exact completed workflow output through the shared gate."""

    archive = Path(zarr_path).expanduser().resolve()
    canonical = canonical_stage_id(stage_id)
    execution_profile = resolve_workflow_execution_profile(execution_profile_id)
    effective_run_scope = run_scope
    if (
        effective_run_scope is None
        and canonical == "track_kinematics"
        and requested_run.startswith("provider/")
    ):
        effective_run_scope = "provider"
    availability = discover_stage_availability(
        archive,
        canonical,
        requested_run=requested_run,
        dependency_runs=dependency_runs,
        run_scope=effective_run_scope,
        execution_profile_id=execution_profile.profile_id,
    )
    verifier = _RUNTIME_STAGE_VERIFIERS.get(canonical)
    if verifier is None or not availability.available:
        return availability
    return verifier(
        archive,
        availability,
        dependency_runs,
        session,
        execution_profile,
    )


__all__ = ["RuntimeVerificationSession", "verify_persisted_stage_output"]
