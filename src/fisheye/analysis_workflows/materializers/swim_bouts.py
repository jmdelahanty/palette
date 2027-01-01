"""Compute swim-bout candidates locally and publish the run atomically."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import zarr

from ...analysis import detect_bouts_multi_level as bout_writer
from ...analysis.megabouts_bout_segmentation import (
    MEGABOUTS_TRAJECTORY_METHOD,
    megabouts_arrays_without_method_errors,
    megabouts_stored_run_errors,
)
from ...analysis.swim_bout_frame_axis import (
    FRAME_AXIS_CONTRACT_SCHEMA_ID,
    canonical_frame_axis_sha256,
    resolve_swim_bout_frame_axis,
)
from ...analysis.swim_bout_recipe_selection import select_megabouts_run_for_recipe
from ...analysis.swim_bout_schema import (
    SWIM_BOUT_RECIPE_SELECTION_ATTR,
    validate_swim_bout_array_manifest,
)
from ...shared.json_safety import json_attr_safe
from ...shared.metadata import resolve_persisted_artifact_fps
from ...shared.run_provenance import build_run_provenance_from_stage_record
from ...shared.zarr_io import open_zarr_root
from ...shared.zarr_run_completion import mark_run_complete, require_runs_parent
from fisheye.shared.atomic_run_publisher import AtomicRunPublishSpec, atomic_publish_run_group
from fisheye.shared.zarr.metadata_equivalence import (
    validate_direct_consolidated_subtree,
)
from fisheye.shared.zarr_helpers import (
    consolidate_metadata_capture_expected_warnings,
)

MATERIALIZATION_SCHEMA_ID = "palette.swim_bout_materialization.v1"
PUBLISH_SCHEMA_ID = "palette.swim_bout_run_publish.v1"
MANAGED_WRITER_ARGUMENTS = {
    "--output-zarr-path",
    "--overwrite",
    "--run-name",
}
_SELECTOR_ATTRS = (
    "latest",
    "latest_complete",
    "latest_pending",
    "authoritative_run",
    "authoritative_run_provenance",
)


@dataclass(frozen=True)
class SwimBoutMaterializationPlan:
    source_zarr: Path
    scratch_root: Path
    local_zarr: Path
    run_name: str
    writer_arguments: tuple[str, ...]
    promote: bool
    parent_selector_attrs: Mapping[str, Any]
    # Make the published run its recipe's current run (Megabouts runs only).
    select_for_recipe: bool = False
    # The recipe-selection attribute as it was when the plan was made
    # (``None`` when the parent had none).
    parent_recipe_selection: Any = None

    @property
    def local_run_path(self) -> Path:
        return self.local_zarr / "analysis" / "swim_bout_runs" / self.run_name

    @property
    def target_run_path(self) -> Path:
        return self.source_zarr / "analysis" / "swim_bout_runs" / self.run_name

    @property
    def run_path(self) -> str:
        return f"analysis/swim_bout_runs/{self.run_name}"

    def to_json(self) -> dict[str, Any]:
        return {
            "schema_id": MATERIALIZATION_SCHEMA_ID,
            "source_zarr": str(self.source_zarr),
            "scratch_root": str(self.scratch_root),
            "local_zarr": str(self.local_zarr),
            "local_run_path": str(self.local_run_path),
            "target_run_path": str(self.target_run_path),
            "run_name": self.run_name,
            "writer_arguments": list(self.writer_arguments),
            "promote": self.promote,
            "selector_eligible": self.promote,
            "parent_selector_attrs": dict(self.parent_selector_attrs),
            "select_for_recipe": self.select_for_recipe,
            "parent_recipe_selection": json_attr_safe(self.parent_recipe_selection),
        }


def _validate_run_name(run_name: str) -> str:
    value = str(run_name).strip()
    if not value or value in {".", ".."} or "/" in value or "\\" in value:
        raise ValueError(f"Unsafe swim-bout run name: {run_name!r}.")
    return value


def _recipe_selection(parent: Any | None) -> Any:
    if parent is None or SWIM_BOUT_RECIPE_SELECTION_ATTR not in parent.attrs:
        return None
    return json_attr_safe(parent.attrs[SWIM_BOUT_RECIPE_SELECTION_ATTR])


def _selections_of_other_recipes(selection: Any, recipe_id: str) -> dict[str, Any]:
    """The entries of every recipe except ``recipe_id``."""

    entries = selection.get("selections") if isinstance(selection, Mapping) else None
    return {
        str(name): entry
        for name, entry in (entries.items() if isinstance(entries, Mapping) else ())
        if str(name) != recipe_id
    }


def _selector_attrs(parent: Any | None) -> dict[str, Any]:
    if parent is None:
        return {}
    return {
        name: json_attr_safe(parent.attrs[name])
        for name in _SELECTOR_ATTRS
        if name in parent.attrs
    }


def build_swim_bout_materialization_plan(
    source_zarr: str | Path,
    *,
    scratch_root: str | Path,
    run_name: str,
    writer_arguments: Sequence[str] = (),
    promote: bool = True,
    select_for_recipe: bool = False,
) -> SwimBoutMaterializationPlan:
    source = Path(source_zarr).expanduser().resolve()
    scratch = Path(scratch_root).expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"Source analysis Zarr not found: {source}")
    try:
        scratch.relative_to(source)
    except ValueError:
        pass
    else:
        raise ValueError(
            "Scratch root must not be inside the authoritative source Zarr."
        )
    name = _validate_run_name(run_name)
    if type(promote) is not bool:
        raise TypeError("promote must be the exact boolean.")
    forwarded = tuple(str(value) for value in writer_arguments)
    if promote and _requests_megabouts(forwarded):
        raise ValueError(MEGABOUTS_PROMOTION_REFUSAL)
    if type(select_for_recipe) is not bool:
        raise TypeError("select_for_recipe must be the exact boolean.")
    if select_for_recipe and (promote or not _requests_megabouts(forwarded)):
        raise ValueError(
            "Selecting a run for its recipe applies to a megabouts_trajectory run "
            "published with --selector-ineligible. The default recipe's run is the "
            "selected run."
        )
    forbidden = sorted(
        argument.split("=", 1)[0]
        for argument in forwarded
        if argument.split("=", 1)[0] in MANAGED_WRITER_ARGUMENTS
    )
    if forbidden:
        raise ValueError(
            "Swim-bout materializer owns these writer arguments: "
            + ", ".join(forbidden)
        )
    target = source / "analysis" / "swim_bout_runs" / name
    if target.exists():
        raise FileExistsError(
            f"Refusing to replace existing authoritative run: {target}"
        )
    root = open_zarr_root(source, mode="r", use_consolidated=False)
    parent = root.get("analysis/swim_bout_runs")
    return SwimBoutMaterializationPlan(
        source_zarr=source,
        scratch_root=scratch,
        local_zarr=scratch / "swim-bout-output.zarr",
        run_name=name,
        writer_arguments=forwarded,
        promote=promote,
        parent_selector_attrs=MappingProxyType(_selector_attrs(parent)),
        select_for_recipe=select_for_recipe,
        parent_recipe_selection=_recipe_selection(parent),
    )


def _is_megabouts_run(attrs: Mapping[str, Any]) -> bool:
    return MEGABOUTS_TRAJECTORY_METHOD in (
        attrs.get("method"),
        attrs.get("detection_method"),
    )


def _requests_megabouts(writer_arguments: Sequence[str]) -> bool:
    arguments = [str(value) for value in writer_arguments]
    for index, argument in enumerate(arguments):
        flag, separator, value = argument.partition("=")
        # The writer's parser accepts unambiguous abbreviations of --method.
        if not (flag.startswith("--me") and "--method".startswith(flag)):
            continue
        if not separator:
            value = arguments[index + 1] if index + 1 < len(arguments) else ""
        if value == MEGABOUTS_TRAJECTORY_METHOD:
            return True
    return False


MEGABOUTS_PROMOTION_REFUSAL = (
    "A megabouts_trajectory swim-bout run cannot become the selected run: no "
    "consumer declares the detection method it accepts, and such a run has no "
    "speed-peak fields. Publish it with --selector-ineligible."
)


def _validate_swim_bout_run(path: Path, *, source_zarr: Path) -> dict[str, Any]:
    errors: list[str] = []
    group = open_zarr_root(path, mode="r")
    attrs = dict(group.attrs)
    if str(attrs.get("palette_run_completion_status")) != "complete":
        errors.append("run is not complete")
    if str(attrs.get("schema_id")) != "palette.swim_bout_runs":
        errors.append("invalid schema_id")
    if int(attrs.get("schema_version", -1)) != 8:
        errors.append("production compact swim-bout schema must be version 8")
    if str(attrs.get("layout")) != "compact_tabular_v2":
        errors.append("production swim-bout layout must be compact_tabular_v2")
    if str(attrs.get("method_version")) != str(bout_writer.METHOD_VERSION):
        errors.append("invalid method_version")
    if str(attrs.get("row_axis")) != "swim_bout_rows":
        errors.append("invalid row_axis")
    errors.extend(validate_swim_bout_array_manifest(group))
    # Megabouts arrays belong to Megabouts runs only; a speed run that
    # carries none is validated exactly as before.
    is_megabouts_run = _is_megabouts_run(attrs)
    errors.extend(megabouts_arrays_without_method_errors(group))
    if not isinstance(attrs.get("parameters"), dict):
        errors.append("missing parameters")
    if not isinstance(attrs.get("source_refs"), dict):
        errors.append("missing source_refs")
    for required in (
        "indexes/candidates",
        "indexes/signal_variants",
        "tables/bouts",
        "signals/detector_signal_mm_s",
        "signals/detector_signal_signal_ids",
    ):
        if group.get(required) is None:
            errors.append(f"missing {required}")

    detector = group.get("signals/detector_signal_mm_s")
    frame_count = None
    if isinstance(detector, zarr.Array) and detector.ndim == 2:
        frame_count = int(detector.shape[1])
    elif detector is not None:
        errors.append("detector signal must be a two-dimensional array")

    default_signal_id = attrs.get("default_signal_id")
    default_detector_row = None
    default_detector_finite_count = None
    detector_signal_ids = group.get("signals/detector_signal_signal_ids")
    if default_signal_id is None:
        errors.append("missing default_signal_id")
    elif not isinstance(detector_signal_ids, zarr.Array):
        errors.append("detector signal IDs must be an array")
    elif not isinstance(detector, zarr.Array) or detector.ndim != 2:
        pass
    elif detector_signal_ids.ndim != 1 or int(detector_signal_ids.shape[0]) != int(
        detector.shape[0]
    ):
        errors.append("detector signal IDs do not align with detector rows")
    else:
        try:
            selected_signal_id = int(default_signal_id)
            signal_ids = np.asarray(detector_signal_ids[:], dtype=np.int64)
            matching_rows = np.flatnonzero(signal_ids == selected_signal_id)
            if matching_rows.size != 1:
                errors.append(
                    "default_signal_id must select exactly one detector row"
                )
            else:
                default_detector_row = int(matching_rows[0])
                default_values = np.asarray(
                    detector[default_detector_row, :],
                    dtype=np.float32,
                )
                default_detector_finite_count = int(
                    np.count_nonzero(np.isfinite(default_values))
                )
                if default_detector_finite_count == 0:
                    errors.append(
                        "default detector signal has no finite physical samples"
                    )
        except (TypeError, ValueError, OverflowError) as exc:
            errors.append(f"invalid default detector selection: {exc}")

    contract = attrs.get("frame_axis_contract")
    if not isinstance(contract, dict):
        errors.append("missing frame_axis_contract")
    elif contract.get("schema_id") != FRAME_AXIS_CONTRACT_SCHEMA_ID:
        errors.append("invalid frame_axis_contract schema")

    axis_count = None
    axis = None
    if frame_count is not None and isinstance(contract, dict):
        try:
            source_root = open_zarr_root(source_zarr, mode="r")
            axis = resolve_swim_bout_frame_axis(
                source_root,
                group,
                expected_length=frame_count,
            )
            axis_count = int(axis.size) if axis is not None else None
            if axis is None:
                errors.append("frame axis did not resolve")
            elif canonical_frame_axis_sha256(axis) != contract.get("content_sha256"):
                errors.append("authoritative frame-axis content hash mismatch")
        except Exception as exc:
            errors.append(f"frame-axis validation failed: {type(exc).__name__}: {exc}")

    megabouts_recipe_id = None
    if is_megabouts_run:
        # A Megabouts run must name a registered recipe, store exactly its
        # record, come from the Megabouts that recipe names, and agree with
        # the frame axis it was resolved against.
        authoritative_frame_rate = None
        try:
            authoritative_frame_rate = resolve_persisted_artifact_fps(
                open_zarr_root(source_zarr, mode="r"),
                attrs,
                artifact_name="megabouts_trajectory swim-bout run",
            )
        except Exception as exc:
            errors.append(
                f"frame-rate validation failed: {type(exc).__name__}: {exc}"
            )
        errors.extend(
            megabouts_stored_run_errors(
                group,
                frame_axis=axis,
                authoritative_frame_rate=authoritative_frame_rate,
            )
        )
        identity = attrs.get("bout_segmentation_recipe")
        if isinstance(identity, dict):
            megabouts_recipe_id = identity.get("recipe_id")
    result = {
        "valid": not errors,
        "errors": errors,
        "schema_version": attrs.get("schema_version"),
        "layout": attrs.get("layout"),
        "detector_frame_count": frame_count,
        "default_signal_id": default_signal_id,
        "default_detector_row": default_detector_row,
        "default_detector_finite_count": default_detector_finite_count,
        "resolved_axis_count": axis_count,
    }
    if megabouts_recipe_id is not None:
        # Only on Megabouts runs, so the stored result of a speed run is unchanged.
        result["bout_segmentation_recipe_id"] = megabouts_recipe_id
    return result


def publish_swim_bout_run(
    plan: SwimBoutMaterializationPlan,
    *,
    materialization_payload: dict[str, Any],
    copy_backend: str,
) -> dict[str, Any]:
    def validate(path: Path) -> dict[str, Any]:
        return _validate_swim_bout_run(path, source_zarr=plan.source_zarr)

    def prepare(root: zarr.Group) -> tuple[zarr.Group]:
        return (require_runs_parent(root.require_group("analysis"), "swim_bout_runs"),)

    def complete(
        _root: zarr.Group,
        parent: zarr.Group,
        run_group: zarr.Group,
    ) -> None:
        parent_for_completion = parent if plan.promote else None
        mark_run_complete(
            run_group,
            parent_group=parent_for_completion,
            run_name=plan.run_name,
            run_provenance=build_run_provenance_from_stage_record(
                run_group.attrs.get("provenance", {}),
                fallback_command="swim_bout_materializer",
            ),
        )
        if plan.promote:
            parent.attrs["latest_complete"] = plan.run_name
            parent.attrs["latest"] = plan.run_name

    def verify(root: zarr.Group) -> None:
        parent = root["analysis/swim_bout_runs"]
        run_group = parent[plan.run_name]
        if run_group.attrs.get("palette_run_completion_status") != "complete" or (
            run_group.attrs.get("stage_selector_eligible") is not False
        ):
            raise RuntimeError(
                "Swim-bout run was not persisted complete and selector-ineligible."
            )
        if plan.promote:
            if (
                str(parent.attrs.get("latest")) != plan.run_name
                or str(parent.attrs.get("latest_complete")) != plan.run_name
            ):
                raise RuntimeError(
                    "Swim-bout run was not persisted behind its parent pointers."
                )
        elif _selector_attrs(parent) != dict(plan.parent_selector_attrs):
            raise RuntimeError(
                "Selector-ineligible swim-bout publication changed parent selectors."
            )
        if _recipe_selection(parent) != json_attr_safe(plan.parent_recipe_selection):
            raise RuntimeError(
                "Swim-bout publication changed the recipe selection before its own "
                "selection step."
            )

    def activate(
        _root: zarr.Group,
        parent: zarr.Group,
        run_group: zarr.Group,
    ) -> None:
        if run_group.attrs.get("palette_run_completion_status") != "complete" or (
            run_group.attrs.get("stage_selector_eligible") is not False
        ):
            raise RuntimeError(
                "Swim-bout activation requires one complete, ineligible run."
            )
        if plan.promote:
            if (
                str(parent.attrs.get("latest")) != plan.run_name
                or str(parent.attrs.get("latest_complete")) != plan.run_name
            ):
                raise RuntimeError(
                    "Swim-bout activation requires exact parent pointers."
                )
            try:
                run_group.attrs["stage_selector_eligible"] = True
            except BaseException:
                if run_group.attrs.get("stage_selector_eligible") is True:
                    return
                raise
            return

        if _selector_attrs(parent) != dict(plan.parent_selector_attrs):
            raise RuntimeError(
                "Selector-ineligible swim-bout finalization observed changed selectors."
            )
        consolidate_metadata_capture_expected_warnings(plan.source_zarr)
        validate_direct_consolidated_subtree(
            plan.source_zarr,
            subtree_path=plan.run_path,
        )
        consolidated_root = open_zarr_root(
            plan.source_zarr,
            mode="r",
            use_consolidated=True,
        )
        consolidated_run = consolidated_root[plan.run_path]
        if (
            consolidated_run.attrs.get("palette_run_completion_status") != "complete"
            or consolidated_run.attrs.get("stage_selector_eligible") is not False
        ):
            raise RuntimeError(
                "Consolidated swim-bout canary is not complete and selector-ineligible."
            )
        if not plan.select_for_recipe:
            return
        # Last step: the run is published, validated and visible.  Only now
        # does it become its recipe's current run; the default selectors and
        # the other recipes' entries stay as they were.
        if _recipe_selection(parent) != json_attr_safe(plan.parent_recipe_selection):
            raise RuntimeError(
                "The swim-bout recipe selection changed while this run was published."
            )
        written = select_megabouts_run_for_recipe(
            parent,
            plan.run_name,
            selected_by="fisheye.analysis_workflows.materializers.swim_bouts",
        )
        selected_recipes = [
            recipe_id
            for recipe_id, entry in written["selections"].items()
            if entry["run_name"] == plan.run_name
        ]
        if len(selected_recipes) != 1:
            raise RuntimeError("Recipe selection does not name this run exactly once.")
        if _selector_attrs(parent) != dict(plan.parent_selector_attrs):
            raise RuntimeError("Recipe selection changed the default selectors.")
        if _selections_of_other_recipes(
            _recipe_selection(parent), selected_recipes[0]
        ) != _selections_of_other_recipes(
            json_attr_safe(plan.parent_recipe_selection), selected_recipes[0]
        ):
            raise RuntimeError("Recipe selection changed another recipe's entry.")
        consolidate_metadata_capture_expected_warnings(plan.source_zarr)
        consolidated_parent = open_zarr_root(
            plan.source_zarr, mode="r", use_consolidated=True
        )["analysis/swim_bout_runs"]
        if _recipe_selection(consolidated_parent) != _recipe_selection(parent):
            raise RuntimeError(
                "Consolidated metadata does not hold the swim-bout recipe selection."
            )

    def repair_failed(_target: Path) -> None:
        if not plan.promote:
            consolidate_metadata_capture_expected_warnings(plan.source_zarr)

    return atomic_publish_run_group(
        AtomicRunPublishSpec(
            source_zarr=plan.source_zarr,
            local_run_path=plan.local_run_path,
            target_run_path=plan.target_run_path,
            run_name=plan.run_name,
            lock_suffix="swim-bout-publish",
            publish_schema_id=PUBLISH_SCHEMA_ID,
            policy="node_local_compute_atomic_run_group_publish",
            rollback_policy=(
                "retain_failed_public_tombstone_leave_unleased_parent_state_untouched"
            ),
        ),
        copy_backend=copy_backend,
        validate_run=validate,
        prepare_parents=prepare,
        complete_run=complete,
        verify_pointers=verify,
        activate_run=activate,
        repair_failed_publication_visibility=repair_failed,
        accept_persisted_activation_on_callback_error=plan.promote,
        payload_metadata={
            "copy_backend": copy_backend,
            "promotion_policy": (
                "complete_ineligible_then_pointers_then_eligibility_final"
                if plan.promote
                else "named_selector_ineligible_candidate_parent_selectors_unchanged"
            ),
            "selector_eligible": plan.promote,
            "materialization": json_attr_safe(materialization_payload),
        },
    )


def materialize_swim_bouts(
    source_zarr: str | Path,
    *,
    scratch_root: str | Path,
    run_name: str,
    writer_arguments: Sequence[str] = (),
    promote: bool = True,
    select_for_recipe: bool = False,
    copy_backend: str = "rsync",
    apply: bool = False,
    keep_scratch: bool = False,
) -> dict[str, Any]:
    plan = build_swim_bout_materialization_plan(
        source_zarr,
        scratch_root=scratch_root,
        run_name=run_name,
        writer_arguments=writer_arguments,
        promote=promote,
        select_for_recipe=select_for_recipe,
    )
    result: dict[str, Any] = {
        "schema_id": MATERIALIZATION_SCHEMA_ID,
        "status": "planned" if not apply else "running",
        "mutates_archive": bool(apply),
        "plan": plan.to_json(),
    }
    if not apply:
        return result
    if plan.scratch_root.exists():
        raise FileExistsError(f"Refusing existing scratch root: {plan.scratch_root}")
    plan.scratch_root.mkdir(parents=True)
    succeeded = False
    try:
        writer_argv = [
            str(plan.source_zarr),
            "--output-zarr-path",
            str(plan.local_zarr),
            "--run-name",
            plan.run_name,
            *plan.writer_arguments,
        ]
        started = time.perf_counter()
        exit_code = bout_writer.main(writer_argv)
        if exit_code not in (None, 0):
            raise RuntimeError(f"Swim-bout writer exited with status {exit_code}.")
        compute_seconds = float(time.perf_counter() - started)
        validation = _validate_swim_bout_run(
            plan.local_run_path,
            source_zarr=plan.source_zarr,
        )
        if not validation["valid"]:
            raise RuntimeError(f"Local swim-bout run is invalid: {validation}")
        if plan.promote and "bout_segmentation_recipe_id" in validation:
            # However the writer was asked, a Megabouts run is never promoted.
            raise RuntimeError(MEGABOUTS_PROMOTION_REFUSAL)
        payload = {
            "source_access": "authoritative_zarr_read_only",
            "compute_output": "node_local_zarr",
            "compute_duration_seconds": compute_seconds,
            "writer_arguments": writer_argv,
            "local_validation": validation,
        }
        local_group = open_zarr_root(plan.local_run_path, mode="a")
        local_group.attrs["node_local_materialization"] = json_attr_safe(payload)
        publish = publish_swim_bout_run(
            plan,
            materialization_payload=payload,
            copy_backend=copy_backend,
        )
        result.update(
            status="complete",
            local_materialization=payload,
            publish=publish,
        )
        succeeded = True
        return result
    finally:
        if succeeded and not keep_scratch and plan.scratch_root.exists():
            shutil.rmtree(plan.scratch_root)


def _default_scratch_root(run_name: str) -> Path:
    user = os.environ.get("USER") or "unknown"
    job_id = os.environ.get("LSB_JOBID") or "manual"
    scratch_user = Path("/scratch") / user
    if scratch_user.is_dir() and os.access(scratch_user, os.W_OK | os.X_OK):
        return scratch_user / job_id / f"palette_swim_bouts_{run_name}"
    return Path(os.environ.get("TMPDIR") or "/tmp") / (
        f"palette_swim_bouts_{job_id}_{run_name}"
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zarr_path", type=Path)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--scratch-root", type=Path)
    parser.add_argument("--copy-backend", choices=("rsync", "python"), default="rsync")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--keep-scratch", action="store_true")
    parser.add_argument(
        "--selector-ineligible",
        action="store_true",
        help="Publish one exact named canary without changing parent selectors.",
    )
    parser.add_argument(
        "--select-for-recipe",
        action="store_true",
        help=(
            "After publishing a megabouts_trajectory run with --selector-ineligible, "
            "make it the current run of its bout-segmentation recipe. The default "
            "run and other recipes' selections are not changed."
        ),
    )
    parser.add_argument("--report", type=Path)
    parser.add_argument("--json", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args, remaining = parser.parse_known_args(argv)
    if remaining and remaining[0] != "--":
        parser.error(
            "unrecognized materializer arguments; place swim-bout writer arguments after --"
        )
    writer_arguments = tuple(remaining[1:] if remaining[:1] == ["--"] else remaining)
    result = materialize_swim_bouts(
        args.zarr_path,
        scratch_root=args.scratch_root or _default_scratch_root(args.run_name),
        run_name=args.run_name,
        writer_arguments=writer_arguments,
        promote=not args.selector_ineligible,
        select_for_recipe=args.select_for_recipe,
        copy_backend=args.copy_backend,
        apply=args.apply,
        keep_scratch=args.keep_scratch,
    )
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(result, indent=None if args.json else 2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
