from __future__ import annotations

import logging
import os
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Tuple, Union

import zarr
from rich.console import Console

from .db import (
    DatasetMetadata,
    Registry,
    RegistryPaths,
    extract_dataset_metadata,
    resolve_dataset_id,
)
from .stage_catalog import canonical_stage_id
from .status_ledger import upsert_recording_step_status
from .write_policy import REGISTRY_WRITES_DISABLED_ENV
from .step_cascade import invalidate_downstream_steps
from ..shared.zarr.stage_arrays import STAGES, StageSpec, validate_run
from ..shared.stage_run_groups import STAGE_RUN_PARENTS
from ..shared.zarr_helpers import open_zarr_group_direct
from ..shared.run_provenance import CLI_RUN_PROVENANCE_ATTR
from ..shared.run_provenance import RUN_PROVENANCE_ATTR
from ..shared.run_provenance import validate_run_provenance
from ..shared.zarr_run_completion import RUN_PROVENANCE_BYPASS_ATTR

_LOGGER = logging.getLogger(__name__)
from ..shared.zarr_run_completion import is_run_complete_in_parent
from ..shared.zarr_run_completion import is_run_selector_eligible
from ..shared.zarr_run_completion import requires_completion_provenance

RegistryInput = Optional[Union[Registry, Path, str]]
ResolveDatasetIdFn = Callable[[zarr.Group, Path], Tuple[str, Optional[str]]]
UpsertStepStatusFn = Callable[..., None]
InvalidateStepsFn = Callable[..., None]


_STEP_RUN_PARENTS = STAGE_RUN_PARENTS

_STAGE_ARRAY_SPEC_ALIASES = {
    # Defensive aliases for legacy callers and tests; current production
    # writers mostly use canonical stage names.
    "refine": "refined_detect",
    "keypoints_refine": "refined_keypoints",
    "assign_ids": "arena_assignment",
    "track": "tracking",
    "tracks": "tracking",
    "eye_angles": "eye_angle",
}

# Stage-array specs were originally diagnostic contracts and still need a
# writer-by-writer audit before every stage can be fail-closed. Completion-marker
# enforcement remains hard for every ok run; array validation is hard only for
# the staged allowlist below. Add canonical stage names here after real-run
# shadow telemetry confirms that the current writers always emit the required
# arrays in ``shared.zarr.stage_arrays``.
_ENFORCE_STAGE_ARRAY_VALIDATION_FOR = frozenset(
    {
        "arena_assignment",
        "crop",
        "detect",
        "detect_quality",
        "keypoints",
        "refined_keypoints",
        "tracking",
    }
)


def safe_zarr_mtime_ns(path: Path) -> Optional[int]:
    try:
        return int(path.stat().st_mtime_ns)
    except OSError:
        return None


def _resolve_completion_run_group(
    root: Optional[zarr.Group],
    *,
    step_name: str,
    run_name: Optional[str],
    zarr_path: Optional[Path] = None,
    completion_group_path: Optional[str] = None,
) -> Optional[tuple[zarr.Group, zarr.Group]]:
    if root is None or not run_name:
        return None

    def _open_direct_path(*parts: str) -> Optional[zarr.Group]:
        if zarr_path is None or not parts:
            return None
        try:
            return open_zarr_group_direct(Path(zarr_path).joinpath(*parts), mode="r")
        except Exception:
            return None

    def _get_child_from_parent(parent: zarr.Group, name: str) -> Optional[zarr.Group]:
        path_parts = [part for part in str(name).strip("/").split("/") if part]
        if not path_parts or any(part in {".", ".."} for part in path_parts):
            return None
        candidate: Any = parent
        for part in path_parts:
            try:
                if part in candidate:
                    candidate = candidate[part]
                    continue
            except Exception:
                pass
            try:
                candidate = candidate.get(part)
            except Exception:
                return None
            if candidate is None:
                return None
        return candidate

    if completion_group_path:
        normalized_path = str(completion_group_path).strip().strip("/")
        path_parts = [part for part in normalized_path.split("/") if part]
        if any(part == ".." for part in path_parts):
            return None
        if path_parts:
            memory_parent: Optional[zarr.Group] = None
            try:
                parent: Any = root
                for part in path_parts[:-1]:
                    parent = parent[part]
                memory_parent = parent
                child = _get_child_from_parent(parent, path_parts[-1])
                if child is not None:
                    return parent, child
            except Exception:
                pass
            if memory_parent is not None:
                direct_child = _open_direct_path(*path_parts)
                if direct_child is not None:
                    return memory_parent, direct_child
            direct_parent = _open_direct_path(*path_parts[:-1])
            if direct_parent is not None:
                direct_child = _get_child_from_parent(direct_parent, path_parts[-1])
                if direct_child is not None:
                    return direct_parent, direct_child

    if step_name == "detect_quality":
        try:
            detect_parent = root.get("detect_runs")
        except Exception:
            detect_parent = None
        if detect_parent is not None:
            try:
                detect_names = detect_parent.group_keys()
            except Exception:
                try:
                    detect_names = detect_parent.keys()
                except Exception:
                    detect_names = []
            for detect_name in detect_names:
                try:
                    quality_parent = detect_parent[detect_name].get("quality_reports")
                except Exception:
                    quality_parent = None
                if quality_parent is None:
                    continue
                child = _get_child_from_parent(quality_parent, run_name)
                if child is not None:
                    return quality_parent, child
                direct_child = _open_direct_path(
                    "detect_runs",
                    str(detect_name),
                    "quality_reports",
                    str(run_name),
                )
                if direct_child is not None:
                    return quality_parent, direct_child
                direct_parent = _open_direct_path(
                    "detect_runs",
                    str(detect_name),
                    "quality_reports",
                )
                if direct_parent is not None:
                    direct_child = _get_child_from_parent(direct_parent, run_name)
                    if direct_child is not None:
                        return direct_parent, direct_child
    for parent_name in _STEP_RUN_PARENTS.get(step_name, (f"{step_name}_runs",)):
        parent = _get_child_from_parent(root, str(parent_name))
        if parent is None:
            direct_parent = _open_direct_path(str(parent_name))
            if direct_parent is None:
                continue
            parent = direct_parent
        child = _get_child_from_parent(parent, run_name)
        if child is not None:
            return parent, child
        direct_child = _open_direct_path(str(parent_name), str(run_name))
        if direct_child is not None:
            return parent, direct_child
    return None


def _stage_array_spec_for_completion(step_name: str) -> Optional[StageSpec]:
    stage_name = _STAGE_ARRAY_SPEC_ALIASES.get(step_name, step_name)
    if stage_name in STAGES:
        return STAGES[stage_name]
    try:
        canonical_name = canonical_stage_id(step_name)
    except KeyError:
        canonical_name = step_name
    stage_name = _STAGE_ARRAY_SPEC_ALIASES.get(canonical_name, canonical_name)
    return STAGES.get(stage_name)


def _validate_completion_run_group(
    parent_group: zarr.Group,
    run_group: zarr.Group,
    *,
    step_name: str,
    run_name: str,
) -> dict[str, Any]:
    if not is_run_complete_in_parent(parent_group, run_group):
        raise RuntimeError(
            f"Refusing to mark {step_name} run {run_name!r} ok because "
            "the Zarr run-completion marker is not complete"
        )
    if not is_run_selector_eligible(run_group):
        raise RuntimeError(
            f"Refusing to mark {step_name} run {run_name!r} ok because "
            "the completed Zarr run is not selector-eligible"
        )

    provenance_details: dict[str, Any] = {
        "run_provenance_validation_enforced": requires_completion_provenance(parent_group),
    }
    if requires_completion_provenance(parent_group):
        attrs = getattr(run_group, "attrs", {})
        bypass = attrs.get(RUN_PROVENANCE_BYPASS_ATTR)
        if isinstance(bypass, Mapping):
            provenance_details.update(
                {
                    "run_provenance_validation_status": "bypassed",
                    "run_provenance_bypass": dict(bypass),
                }
            )
        else:
            payload = attrs.get(RUN_PROVENANCE_ATTR)
            source = RUN_PROVENANCE_ATTR
            if not isinstance(payload, Mapping):
                payload = attrs.get(CLI_RUN_PROVENANCE_ATTR)
                source = CLI_RUN_PROVENANCE_ATTR
            result = validate_run_provenance(payload if isinstance(payload, Mapping) else None)
            provenance_details.update(
                {
                    "run_provenance_validation_status": "ok" if result.valid else "invalid",
                    "run_provenance_validation_source": source if isinstance(payload, Mapping) else None,
                }
            )
            if result.errors:
                provenance_details["run_provenance_validation_errors"] = list(result.errors)
            if not result.valid:
                raise RuntimeError(
                    f"Refusing to mark {step_name} run {run_name!r} ok because "
                    f"required run provenance failed validation: {'; '.join(result.errors)}"
                )
    else:
        provenance_details["run_provenance_validation_status"] = "not_required"

    spec = _stage_array_spec_for_completion(step_name)
    if spec is None:
        return {
            **provenance_details,
            "stage_array_validation_status": "no_spec",
            "stage_array_validation_enforced": False,
            "stage_array_validation_warnings": [
                f"no StageSpec for step {step_name!r}; skipped array validation"
            ],
        }

    enforced = spec.stage_name in _ENFORCE_STAGE_ARRAY_VALIDATION_FOR
    eye_angle_manifest_validator = None
    if spec.stage_name == "eye_angle":
        from fisheye.analysis.eye_angle_analysis import (
            validate_eye_angle_persisted_contract_manifests,
        )

        eye_angle_manifest_validator = validate_eye_angle_persisted_contract_manifests
    result = validate_run(
        run_group,
        spec,
        eye_angle_manifest_validator=eye_angle_manifest_validator,
    )
    details: dict[str, Any] = {
        **provenance_details,
        "stage_array_validation_status": "ok" if result.valid else "invalid",
        "stage_array_validation_stage": spec.stage_name,
        "stage_array_validation_enforced": enforced,
    }
    if result.errors:
        details["stage_array_validation_errors"] = list(result.errors)
    if result.warnings:
        details["stage_array_validation_warnings"] = list(result.warnings)

    if enforced and not result.valid:
        errors = "; ".join(result.errors)
        raise RuntimeError(
            f"Refusing to mark {step_name} run {run_name!r} ok because "
            f"required Zarr arrays failed validation: {errors}"
        )
    return details


def _merge_validation_details(
    details_json: Optional[Mapping[str, Any]],
    validation_details: Mapping[str, Any],
) -> Optional[dict[str, Any]]:
    details = dict(details_json) if isinstance(details_json, Mapping) else {}
    # The live validator is authoritative for these keys; overwrite any stale
    # caller-supplied validation payload from an earlier attempt.
    details.update(validation_details)
    return details or None


def _resolve_registry_input(
    registry: RegistryInput,
    *,
    auto_registry_from_env: bool,
    require_env_registry_exists: bool,
) -> tuple[Optional[Registry], bool]:
    if isinstance(registry, Registry):
        return registry, False

    if registry is not None and not isinstance(registry, (Path, str)):
        return registry, False  # type: ignore[return-value]

    if registry is not None:
        path = Path(registry).expanduser().resolve()
        return Registry(path), True

    if not auto_registry_from_env:
        return None, False

    inferred = RegistryPaths.from_env(Path.cwd()).path.expanduser().resolve()
    if require_env_registry_exists and not inferred.exists():
        return None, False
    return Registry(inferred), True


def _refresh_run_inventory(
    registry_db: Any, dataset_id: str, *, console: Optional[Console]
) -> None:
    """Rescan one dataset's run inventory after a stage publication; fail open.

    Runs only after the stage's status transaction has committed, so the
    stage's own result is already decided. Skipped when the registry has no
    inventory tables (before migration 086). A scan or write failure is always
    logged (and printed when a console is given) and leaves the dataset's
    previous inventory rows in place, whose ``scanned_utc`` then shows they
    are older than the stage; it never changes the stage completion result.
    """

    exists = getattr(registry_db, "_sqlite_object_exists", None)
    if not callable(exists) or not exists("zarr_run_scans", object_types=("table",)):
        return
    try:
        from .run_inventory import rescan_dataset

        rescan_dataset(registry_db, dataset_id)
    except Exception as exc:  # fail open: inventory is a projection
        _LOGGER.warning(
            "run inventory was not refreshed for %s: %s", dataset_id, exc, exc_info=True
        )
        if console is not None:
            console.print(
                "[yellow]Warning:[/yellow] run inventory was not refreshed for "
                f"{dataset_id}: {exc}"
            )


def emit_stage_completion(
    root: Optional[zarr.Group],
    zarr_path: Path,
    *,
    step_name: str,
    status: str,
    source: str,
    run_name: Optional[str] = None,
    method: Optional[str] = None,
    coverage_pct: Optional[float] = None,
    review_status_json: Optional[Mapping[str, Any]] = None,
    details_json: Optional[Mapping[str, Any]] = None,
    console: Optional[Console] = None,
    warning_label: Optional[str] = None,
    registry: RegistryInput = None,
    auto_registry_from_env: bool = True,
    require_env_registry_exists: bool = True,
    invalidate_on_ok: bool = True,
    trigger_run_name: Optional[str] = None,
    completion_group_path: Optional[str] = None,
    metadata: Optional[DatasetMetadata] = None,
    upsert_dataset_row: bool = True,
    resolve_dataset_id_fn: ResolveDatasetIdFn = resolve_dataset_id,
    upsert_step_status_fn: UpsertStepStatusFn = upsert_recording_step_status,
    invalidate_steps_fn: InvalidateStepsFn = invalidate_downstream_steps,
    require_complete_invalidation: bool = False,
) -> bool:
    registry_db: Optional[Registry] = None
    close_registry = False
    try:
        # Exact "1" only (stricter than write_policy.registry_writes_disabled);
        # aligning it is a separate enforcement correction.
        if os.environ.get(REGISTRY_WRITES_DISABLED_ENV) == "1":
            return False
        registry_db, close_registry = _resolve_registry_input(
            registry,
            auto_registry_from_env=auto_registry_from_env,
            require_env_registry_exists=require_env_registry_exists,
        )
        if registry_db is None:
            return False

        resolved_path = Path(zarr_path).expanduser().resolve()
        validation_details: dict[str, Any] = {}
        if status == "ok" and run_name:
            if root is None:
                raise RuntimeError(
                    f"Refusing to mark {step_name} run {run_name!r} ok because "
                    "root is required to verify Zarr run completion"
                )
            completion_groups = _resolve_completion_run_group(
                root,
                step_name=step_name,
                run_name=run_name,
                zarr_path=resolved_path,
                completion_group_path=completion_group_path,
            )
            if completion_groups is None:
                raise RuntimeError(
                    f"Refusing to mark {step_name} run {run_name!r} ok because "
                    "the Zarr run group could not be resolved"
                )
            completion_parent_group, completion_group = completion_groups
            validation_details = _validate_completion_run_group(
                completion_parent_group,
                completion_group,
                step_name=step_name,
                run_name=run_name,
            )
        if metadata is None:
            if root is None:
                raise ValueError("root is required when metadata is not provided")
            metadata = extract_dataset_metadata(
                root,
                resolved_path,
                resolve_dataset_id_fn=resolve_dataset_id_fn,
            )
        metadata_session_uuid = getattr(metadata, "session_uuid", None)
        metadata_recording_id = getattr(metadata, "recording_id", None)
        # Keep every registry mutation for one stage publication inside one
        # short SQLite writer transaction.  Zarr validation above remains
        # outside the lock so parallel workers do not hold the shared registry
        # while reading PRFS metadata.
        transaction_factory = getattr(registry_db, "_transaction_context", None)
        transaction = (
            transaction_factory() if callable(transaction_factory) else nullcontext()
        )
        with transaction:
            # B7: stage status is separate from identity publication.  A
            # dataset bound to a verified current-source import is owned by the
            # recording identity authority, so stage completion records status
            # against that bound row and never upserts its identity/context.
            bound_lookup = getattr(registry_db, "verified_source_dataset_at_path", None)
            bound_dataset = (
                bound_lookup(resolved_path) if callable(bound_lookup) else None
            )
            dataset_id = metadata.dataset_id
            resolve_effective_dataset_id = getattr(
                registry_db, "resolve_effective_dataset_id", None
            )
            if bound_dataset is not None:
                dataset_id = str(bound_dataset["dataset_id"])
                metadata_recording_id = bound_dataset["recording_id"]
                registry_db.mark_dataset_seen(dataset_id)
            elif callable(resolve_effective_dataset_id):
                dataset_id = resolve_effective_dataset_id(
                    metadata.dataset_id,
                    session_uuid=metadata_session_uuid,
                    zarr_path=resolved_path,
                )
            if upsert_dataset_row and bound_dataset is None:
                registry_db.upsert_dataset(
                    dataset_id,
                    session_uuid=metadata_session_uuid,
                    zarr_path=resolved_path,
                    recording_id=metadata_recording_id,
                    zarr_use=getattr(metadata, "zarr_use", None),
                    zarr_purpose=getattr(metadata, "zarr_purpose", None),
                )
            upsert_step_status_fn(
                registry_db,
                dataset_id=dataset_id,
                recording_id=metadata_recording_id,
                step_name=step_name,
                status=status,
                run_name=run_name,
                method=method,
                coverage_pct=coverage_pct,
                review_status_json=(
                    dict(review_status_json)
                    if isinstance(review_status_json, Mapping)
                    else None
                ),
                details_json=_merge_validation_details(
                    details_json, validation_details
                ),
                source=source,
                zarr_mtime_ns=safe_zarr_mtime_ns(resolved_path),
            )
            if invalidate_on_ok and status == "ok":
                invalidation = invalidate_steps_fn(
                    registry_db,
                    dataset_id=dataset_id,
                    step_name=step_name,
                    source=source,
                    recording_id=metadata_recording_id,
                    trigger_run_name=(
                        trigger_run_name if trigger_run_name is not None else run_name
                    ),
                )
                if require_complete_invalidation and invalidation.get("errors"):
                    raise RuntimeError(
                        "downstream registry invalidation failed: "
                        + "; ".join(str(item) for item in invalidation["errors"])
                    )
        # After the status transaction, outside the writer lock: the scan
        # reads Zarr metadata, which must not hold the shared registry.
        _refresh_run_inventory(registry_db, dataset_id, console=console)
        return True
    except Exception as exc:
        if console is not None:
            target = warning_label or step_name
            console.print(
                "[yellow]Warning:[/yellow] failed to write recording step status "
                f"for {target}: {exc}"
            )
        return False
    finally:
        if close_registry and registry_db is not None:
            registry_db.close()
