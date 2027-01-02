"""Per-row eye verdicts of one explicitly named subject-mask quality run.

A consumer that gates eye measurements on mask quality reads only the
``proposed_component_usable`` columns of ``eye_left`` and ``eye_right``.  This
module resolves one named ``subject_mask_quality_runs/<run>`` (never a
selector), admits it with the existing publication validator
(``validate_subject_mask_quality_publication``: manifest envelope, decoded
array digests, refined and raw source manifests, direct/consolidated metadata
and physical plan) and seals what was admitted in a self-digested record.  It
reads verdict and row-identity arrays in bounded row blocks and never opens a
mask array.

The dense pixels are bound by digest, not re-hashed: the quality run's own
dense ``masks_roi`` digest is compared with the refined member manifest's
``masks_roi`` declaration and must be equal.  A run whose dense digest uses
another rule than the refined declaration is refused: its pixels cannot be
shown to be the refined member's without re-hashing them.

The record is consumer evidence, not quality authority: it applies no recipe
policy (the consumer decides which recipes it admits) and grants no selector
or review status.

A component-generic record (``palette.subject_mask_quality_component_verdict_record``
v2, ``build_subject_mask_quality_component_verdict_record``) seals the same
admission for one named component's ``proposed_component_usable`` column (for
example ``subject_body``) plus that column's digest; its caller names the
recipes it admits.  Optionally (``judged_metric_id=``) it also seals the
``observation_metric_valid`` column of one observation metric the run
declares, for recipes whose metric validity marks the rows they judged (a
three-state consumer: unusable / not judged / usable).  The module applies
no recipe policy: the caller names the metric.  The eye-verdict record above
is unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np
import zarr

from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.zarr.subject_mask_core_publication import (
    SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE,
)
from fisheye.shared.zarr.subject_mask_final_layout_units import (
    SUBJECT_MASK_COMPOSABLE_LOGICAL_IDENTITY_ALGORITHM,
)
from fisheye.shared.zarr.subject_mask_quality_manifest import (
    SUBJECT_MASK_QUALITY_ARRAY_DIGEST_ALGORITHM,
    SUBJECT_MASK_QUALITY_RAW_BOUND_RUN_MANIFEST_SCHEMA_VERSION,
    SUBJECT_MASK_QUALITY_RUN_MANIFEST_ATTRIBUTE,
    component_registry_from_manifest,
    quality_profile_from_manifest,
    quality_source_from_manifest,
    validate_receipt_bound_subject_mask_quality_publication,
    validate_subject_mask_quality_publication,
)
from fisheye.shared.zarr.subject_mask_quality_publication import (
    subject_mask_quality_metadata_declaration_maps,
)
from fisheye.shared.zarr.subject_mask_quality_raw_source import (
    quality_raw_source_from_manifest,
)
from fisheye.shared.zarr.subject_mask_quality_schema import (
    SUBJECT_MASK_QUALITY_SCHEMA_V1,
    SubjectMaskQualityAnySourceReference,
    SubjectMaskQualityComposableSourceReference,
    SubjectMaskQualitySourceReference,
)
from fisheye.shared.zarr_run_completion import (
    RUN_COMPLETION_STATUS_ATTR,
    RUN_STATUS_COMPLETE,
)

SUBJECT_MASK_QUALITY_RUNS_FAMILY = "subject_mask_quality_runs"
SUBJECT_MASK_QUALITY_EYE_VERDICT_RECORD_SCHEMA_ID = (
    "palette.subject_mask_quality_eye_verdict_record"
)
# Version 2: the fixed ``refined_dense_digest_statement`` became the
# ``refined_dense_digest_comparison`` block (the gate was never released).
SUBJECT_MASK_QUALITY_EYE_VERDICT_RECORD_SCHEMA_VERSION = 2
SUBJECT_MASK_QUALITY_EYE_VERDICT_ARRAY = "proposed_component_usable"
SUBJECT_MASK_QUALITY_EYE_VERDICT_COMPONENTS = ("eye_left", "eye_right")
SUBJECT_MASK_QUALITY_ROW_IDENTITY_ARRAYS = (
    "instance_key",
    "source_acquisition_frame_index",
    "source_mask_row_ids",
)
SUBJECT_MASK_QUALITY_EYE_VERDICT_VALIDATION = (
    "validate_subject_mask_quality_publication: manifest envelope, decoded array "
    "digests, refined and raw source manifests, direct and consolidated metadata, "
    "physical storage plan"
)
SUBJECT_MASK_QUALITY_EYE_VERDICT_BLOCK_ROWS = 65_536
_RECORDED_ARRAYS = (
    SUBJECT_MASK_QUALITY_EYE_VERDICT_ARRAY,
    *SUBJECT_MASK_QUALITY_ROW_IDENTITY_ARRAYS,
)
_SELECTOR_NAMES = frozenset(
    {"latest", "latest_complete", "latest_pending", "authoritative_run"}
)
_RECORD_FIELDS = frozenset(
    {
        "schema_id",
        "schema_version",
        "run_name",
        "run_path",
        "run_completion_status",
        "manifest_schema_version",
        "manifest_payload_digest",
        "manifest_sha256",
        "profile_id",
        "profile_version",
        "profile_digest",
        "policy_digest",
        "refined_source",
        "raw_source",
        "row_count",
        "component_labels",
        "eye_component_columns",
        "arrays",
        "eye_unusable_row_counts",
        "validation",
        "quality_store",
        "refined_source_arrays_verified",
        "refined_dense_digest_comparison",
        "record_sha256",
    }
)
# Refined row-identity arrays a quality source (whole-array or composable)
# binds by their whole-array digest; re-hashed from the recording's refined
# member by the admission.  masks_roi (the dense pixels) is deliberately not
# re-hashed.
_REFINED_NARROW_SOURCE_ARRAYS = (
    "instance_key",
    "source_crop_row_ids",
    "source_acquisition_frame_index",
    "frame_row_offsets",
    "available_channels",
)
QUALITY_STORE_RECORDING_ARCHIVE = "recording_archive"
# The only admitted outcome of comparing the quality run's dense masks_roi
# digest with the refined member manifest's masks_roi declaration (no pixels
# are re-hashed; any other outcome is refused).
REFINED_DENSE_DIGEST_EQUAL = "equal"
# The two masks_roi digest rules a refined core manifest declares:
# sha256 over the whole array's C-order decoded bytes (``sha256``), or
# per-256-row unit digests (the comparable digest is the canonical-JSON
# sha256 of the whole declaration, which is what a composable quality source
# carries as ``dense_array_logical_identity_digest``).
_DENSE_DIGEST_RULES = frozenset(
    {
        SUBJECT_MASK_QUALITY_ARRAY_DIGEST_ALGORITHM,
        SUBJECT_MASK_COMPOSABLE_LOGICAL_IDENTITY_ALGORITHM,
    }
)
_DENSE_COMPARISON_FIELDS = frozenset(
    {
        "quality_source_digest_algorithm",
        "quality_source_digest",
        "refined_manifest_digest_algorithm",
        "refined_manifest_digest",
        "outcome",
        "masks_roi_rehashed",
    }
)


def exact_subject_mask_quality_run_name(value: Any) -> str:
    """One explicit quality run name; selectors and empty names are refused.

    ``subject_mask_quality_runs/<run>`` is accepted and reduced to ``<run>``.
    """

    if type(value) is not str:
        raise ValueError("A subject-mask quality run must be named explicitly.")
    text = value.strip().strip("/")
    prefix = f"{SUBJECT_MASK_QUALITY_RUNS_FAMILY}/"
    if text.startswith(prefix):
        text = text[len(prefix):]
    if not text or "/" in text or "\\" in text or text in {".", ".."}:
        raise ValueError(
            f"Subject-mask quality run {value!r} is not one exact "
            f"{SUBJECT_MASK_QUALITY_RUNS_FAMILY}/<run> name."
        )
    if text in _SELECTOR_NAMES:
        raise ValueError(
            f"Subject-mask quality run {value!r} is a selector; name one run "
            "explicitly (there is no latest selector for quality gates)."
        )
    return text


def _local_archive_path(root: Any) -> Path:
    store_root = getattr(getattr(root, "store", None), "root", None)
    group_path = str(getattr(root, "path", "") or "")
    if store_root is None or group_path:
        raise ValueError(
            "Subject-mask quality verdicts require the archive root of a local "
            "Zarr store (direct and consolidated metadata are read from disk)."
        )
    return Path(store_root)


def _sha256_blocks(array: Any, *, block_rows: int) -> str:
    """``sha256_c_contiguous_bytes_v1`` over bounded row blocks."""

    digest = hashlib.sha256()
    rows = int(array.shape[0])
    for start in range(0, rows, block_rows):
        block = np.ascontiguousarray(np.asarray(array[start : min(rows, start + block_rows)]))
        digest.update(block.view(np.uint8))
    return digest.hexdigest()


def _require_sha256(value: Any, *, name: str) -> str:
    if (
        type(value) is not str
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{name} must be one lowercase hexadecimal SHA-256.")
    return value


def resolve_subject_mask_quality_store_path(quality_store: Any) -> Path:
    """The resolved absolute path of one existing separate quality store."""

    if not isinstance(quality_store, (str, Path)) or not str(quality_store).strip():
        raise ValueError("A subject-mask quality store must be one path.")
    path = Path(quality_store).expanduser().resolve()
    if not path.is_dir():
        raise ValueError(f"Subject-mask quality store {path} is absent.")
    return path


def _open_quality_store(root: Any, quality_store: Any) -> tuple[Any, Path, Any]:
    """(quality root, its local path, the recorded store identity)."""

    if quality_store is None:
        return root, _local_archive_path(root), QUALITY_STORE_RECORDING_ARCHIVE
    path = resolve_subject_mask_quality_store_path(quality_store)
    archive = _local_archive_path(root).expanduser().resolve()
    if path == archive or archive in path.parents or path in archive.parents:
        raise ValueError(
            f"Subject-mask quality store {path} is, or overlaps, the recording "
            f"archive {archive}; name no quality store for a run inside the recording."
        )
    quality_root = zarr.open_group(str(path), mode="r", use_consolidated=False)
    return quality_root, path, str(path)


def _refined_dense_digest_comparison(
    source: SubjectMaskQualityAnySourceReference,
    refined_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare the quality run's dense digest with the refined manifest's.

    The quality side is the source the quality manifest binds: a whole-array
    source carries ``dense_array_values_sha256`` (sha256 over the masks'
    C-order decoded bytes, ``sha256_c_contiguous_bytes_v1``); a composable
    source carries the refined ``masks_roi`` unit identity and its
    canonical-JSON digest.  The refined side is the refined core manifest's
    ``logical_content`` ``masks_roi`` declaration, whole-array (``sha256``)
    or composable units.  The two must use the same rule and be equal.
    Refused: digests that differ; two different rules (the quality run's
    pixels cannot be shown to be the refined member's without re-hashing
    them, which this metadata-level comparison does not do); a refined
    manifest that declares no ``masks_roi`` digest or an unknown rule.
    Reads metadata only.
    """

    try:
        declaration = refined_manifest["payload"]["logical_content"]["document"][
            "arrays"
        ]["masks_roi"]
    except (KeyError, TypeError):
        declaration = None
    if not isinstance(declaration, Mapping):
        raise ValueError(
            "The refined member manifest declares no masks_roi digest to compare "
            "with the quality run's dense digest."
        )
    refined_rule = declaration.get("digest_algorithm")
    if refined_rule not in _DENSE_DIGEST_RULES:
        raise ValueError(
            "The refined member manifest declares an unsupported masks_roi digest "
            f"rule {refined_rule!r}."
        )
    if refined_rule == SUBJECT_MASK_QUALITY_ARRAY_DIGEST_ALGORITHM:
        refined_digest = _require_sha256(
            declaration.get("sha256"), name="refined manifest masks_roi sha256"
        )
    else:
        try:
            refined_digest = canonical_json_sha256(dict(declaration))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"The refined member manifest masks_roi declaration is not strict JSON: {exc}"
            ) from exc
    if isinstance(source, SubjectMaskQualityComposableSourceReference):
        quality_rule = SUBJECT_MASK_COMPOSABLE_LOGICAL_IDENTITY_ALGORITHM
        quality_digest = source.dense_array_logical_identity_digest
    elif isinstance(source, SubjectMaskQualitySourceReference):
        quality_rule = SUBJECT_MASK_QUALITY_ARRAY_DIGEST_ALGORITHM
        quality_digest = source.dense_array_values_sha256
    else:  # pragma: no cover - the manifest parser owns the source kinds
        raise ValueError("Unsupported subject-mask quality source kind.")
    if quality_rule != refined_rule:
        hint = ""
        if (
            quality_rule == SUBJECT_MASK_QUALITY_ARRAY_DIGEST_ALGORITHM
            and refined_rule == SUBJECT_MASK_COMPOSABLE_LOGICAL_IDENTITY_ALGORITHM
        ):
            hint = (
                " A whole-array quality source over a per-row-unit refined member "
                "was made by a refined-member quality driver from before the "
                "per-unit seal: re-make it with the current driver "
                "(publish_refined_member_quality) under a new run name."
            )
        raise ValueError(
            f"The quality run's dense masks_roi digest uses rule {quality_rule} and "
            f"the refined member manifest's masks_roi digest uses rule {refined_rule}: "
            "the run's dense pixels cannot be shown to be the refined member's "
            "without re-hashing them, so the run is refused. Make the quality run "
            "again with a producer that seals the refined member's own digest "
            "rule." + hint
        )
    if quality_digest != refined_digest:
        raise ValueError(
            f"The quality run's dense masks_roi digest ({quality_rule}) differs "
            "from the refined member manifest's masks_roi digest: the run was "
            "computed over other pixels than the refined member it binds."
        )
    return {
        "quality_source_digest_algorithm": quality_rule,
        "quality_source_digest": quality_digest,
        "refined_manifest_digest_algorithm": str(refined_rule),
        "refined_manifest_digest": refined_digest,
        "outcome": REFINED_DENSE_DIGEST_EQUAL,
        "masks_roi_rehashed": False,
    }


def build_subject_mask_quality_eye_verdict_record(
    root: Any,
    run_name: Any,
    *,
    quality_store: Any = None,
    block_rows: int = SUBJECT_MASK_QUALITY_EYE_VERDICT_BLOCK_ROWS,
) -> dict[str, Any]:
    """Admit one named quality run with the publication validator and seal it.

    ``root`` is the recording archive (where the refined and raw members
    live).  The quality run is read from that archive, or, when
    ``quality_store`` names one, from that separate store (a standalone
    selector-ineligible quality publication), opened read-only.  Refuses an
    absent, incomplete or invalid run, a run whose refined (or raw) member
    manifest in the recording does not reproduce the digest the run binds, a
    source (whole-array or composable) whose refined row-identity array
    digests differ from the recording's refined member, a run whose dense
    ``masks_roi`` digest differs from the refined member manifest's
    ``masks_roi`` digest or uses
    another digest rule (``refined_dense_digest_comparison`` records the
    equality it checked), and a run without both eye components.
    """

    name = exact_subject_mask_quality_run_name(run_name)
    run_path = f"{SUBJECT_MASK_QUALITY_RUNS_FAMILY}/{name}"
    quality_root, archive, store_identity = _open_quality_store(root, quality_store)
    group = quality_root.get(run_path)
    if not isinstance(group, zarr.Group):
        raise ValueError(f"Subject-mask quality run {run_path} is absent.")
    if group.attrs.get(RUN_COMPLETION_STATUS_ATTR) != RUN_STATUS_COMPLETE:
        raise ValueError(
            f"Subject-mask quality run {run_path} is not complete "
            f"({RUN_COMPLETION_STATUS_ATTR}="
            f"{group.attrs.get(RUN_COMPLETION_STATUS_ATTR)!r})."
        )
    manifest = group.attrs.get(SUBJECT_MASK_QUALITY_RUN_MANIFEST_ATTRIBUTE)
    if not isinstance(manifest, Mapping):
        raise ValueError(f"Subject-mask quality run {run_path} has no sealed run_manifest.")
    manifest = dict(manifest)
    payload = manifest.get("payload")
    if not isinstance(payload, Mapping):
        raise ValueError(f"Subject-mask quality run {run_path} manifest has no payload.")
    if payload.get("run_id") != name:
        raise ValueError(
            f"Subject-mask quality run {run_path} manifest names run "
            f"{payload.get('run_id')!r}."
        )
    logical_schema = payload.get("logical_schema")
    if not isinstance(logical_schema, Mapping):
        raise ValueError(f"Subject-mask quality run {run_path} has no logical schema.")
    source = quality_source_from_manifest(payload["source_refined_subject_mask_snapshot"])
    refined_path = f"refined_subject_masks_runs/{source.run_name}"
    refined = root.get(refined_path)
    refined_manifest = (
        refined.attrs.get(SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE)
        if isinstance(refined, zarr.Group)
        else None
    )
    if not isinstance(refined_manifest, Mapping):
        raise ValueError(
            f"Subject-mask quality run {run_path} binds {refined_path}, which has no "
            "core run_manifest in this archive."
        )
    refined_manifest = dict(refined_manifest)
    verified_refined_arrays: list[str] = []
    for array_name in _REFINED_NARROW_SOURCE_ARRAYS:
        # Both source kinds bind each narrow array by its whole-array
        # sha256_c_contiguous_bytes_v1 digest (a composable source carries
        # it in the array's logical identity; its schema requires that rule).
        if isinstance(source, SubjectMaskQualityComposableSourceReference):
            expected_digest = source.source_array_logical_identities[array_name]["sha256"]
        else:
            expected_digest = source.source_array_values_sha256[array_name]
        node = refined.get(array_name)
        if node is None or _sha256_blocks(node, block_rows=int(block_rows)) != expected_digest:
            raise ValueError(
                f"Subject-mask quality run {run_path} binds a {refined_path}/"
                f"{array_name} digest that the recording's refined member does "
                "not reproduce."
            )
        verified_refined_arrays.append(array_name)
    refined_payload_digest = _require_sha256(
        refined_manifest.get("payload_digest"),
        name=f"{refined_path} run_manifest payload_digest",
    )
    if canonical_json_sha256(refined_manifest.get("payload")) != refined_payload_digest:
        raise ValueError(
            f"{refined_path} run_manifest payload does not reproduce its payload_digest."
        )
    try:
        dense_comparison = _refined_dense_digest_comparison(source, refined_manifest)
    except ValueError as exc:
        raise ValueError(f"Subject-mask quality run {run_path}: {exc}") from exc
    raw_bound = (
        manifest.get("schema_version")
        == SUBJECT_MASK_QUALITY_RAW_BOUND_RUN_MANIFEST_SCHEMA_VERSION
    )
    raw_record: Optional[dict[str, Any]] = None
    raw_manifest: Optional[dict[str, Any]] = None
    if raw_bound:
        raw = quality_raw_source_from_manifest(payload["source_raw_subject_mask_snapshot"])
        raw_path = f"subject_mask_runs/{raw.run_name}"
        raw_group = root.get(raw_path)
        live_raw = (
            raw_group.attrs.get(SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE)
            if isinstance(raw_group, zarr.Group)
            else None
        )
        if not isinstance(live_raw, Mapping):
            raise ValueError(
                f"Raw-bound subject-mask quality run {run_path} binds {raw_path}, which "
                "has no core run_manifest in this archive."
            )
        raw_manifest = dict(live_raw)
        raw_record = {
            "run_name": raw.run_name,
            "run_path": raw_path,
            "manifest_sha256": raw.manifest_digest,
            "manifest_payload_digest": raw.manifest_payload_digest,
        }

    plans = payload.get("storage_plan", {}).get("arrays") if isinstance(
        payload.get("storage_plan"), Mapping
    ) else None
    if not isinstance(plans, list):
        raise ValueError(f"Subject-mask quality run {run_path} has no storage plan.")

    class _Entry:
        def __init__(self, path: str) -> None:
            self.rule = type("_Rule", (), {"path": path})()

    class _Plans:
        entries = tuple(_Entry(str(item["path"])) for item in plans)

    direct, consolidated = subject_mask_quality_metadata_declaration_maps(
        archive, run_id=name, plans=_Plans()
    )
    arrays = {path: group[path] for path in SUBJECT_MASK_QUALITY_SCHEMA_V1.binding_paths}
    errors = validate_subject_mask_quality_publication(
        manifest,
        direct_metadata_declarations=direct,
        consolidated_metadata_declarations=consolidated,
        arrays=arrays,
        source_manifest=refined_manifest,
        raw_source_manifest=raw_manifest,
    )
    if errors:
        raise ValueError(
            f"Subject-mask quality run {run_path} fails publication validation: "
            + "; ".join(errors)
        )

    profile = quality_profile_from_manifest(logical_schema["profile"])
    registry = component_registry_from_manifest(logical_schema["components"])
    labels = [str(label) for label in registry.labels]
    missing = [
        component
        for component in SUBJECT_MASK_QUALITY_EYE_VERDICT_COMPONENTS
        if component not in labels
    ]
    if missing:
        raise ValueError(
            f"Subject-mask quality run {run_path} has no {missing!r} component(s)."
        )
    columns = {
        component: labels.index(component)
        for component in SUBJECT_MASK_QUALITY_EYE_VERDICT_COMPONENTS
    }
    row_count = int(logical_schema["dimensions"]["n_rois"])
    declarations = payload["logical_content"]["document"]["arrays"]
    recorded_arrays = {}
    for path in _RECORDED_ARRAYS:
        declaration = declarations[path]
        if declaration.get("digest_algorithm") != SUBJECT_MASK_QUALITY_ARRAY_DIGEST_ALGORITHM:
            raise ValueError(f"Subject-mask quality {path} digest algorithm is unsupported.")
        recorded_arrays[path] = {
            "shape": [int(value) for value in declaration["shape"]],
            "dtype": str(declaration["dtype"]),
            "digest_algorithm": SUBJECT_MASK_QUALITY_ARRAY_DIGEST_ALGORITHM,
            "sha256": _require_sha256(declaration["sha256"], name=f"{path} sha256"),
        }
    verdicts = group[SUBJECT_MASK_QUALITY_EYE_VERDICT_ARRAY]
    if tuple(int(value) for value in verdicts.shape) != (row_count, len(labels)) or (
        np.dtype(verdicts.dtype) != np.dtype(bool)
    ):
        raise ValueError(
            f"Subject-mask quality {SUBJECT_MASK_QUALITY_EYE_VERDICT_ARRAY} is not one "
            f"({row_count}, {len(labels)}) bool array."
        )
    counts = {"eye_left": 0, "eye_right": 0, "either_eye": 0, "both_eyes": 0}
    for start in range(0, row_count, int(block_rows)):
        block = np.asarray(verdicts[start : min(row_count, start + int(block_rows))])
        unusable = ~block[:, [columns["eye_left"], columns["eye_right"]]]
        counts["eye_left"] += int(unusable[:, 0].sum())
        counts["eye_right"] += int(unusable[:, 1].sum())
        counts["either_eye"] += int(unusable.any(axis=1).sum())
        counts["both_eyes"] += int(unusable.all(axis=1).sum())
    body = {
        "schema_id": SUBJECT_MASK_QUALITY_EYE_VERDICT_RECORD_SCHEMA_ID,
        "schema_version": SUBJECT_MASK_QUALITY_EYE_VERDICT_RECORD_SCHEMA_VERSION,
        "run_name": name,
        "run_path": run_path,
        "run_completion_status": RUN_STATUS_COMPLETE,
        "manifest_schema_version": int(manifest["schema_version"]),
        "manifest_payload_digest": _require_sha256(
            manifest.get("payload_digest"), name="quality manifest payload_digest"
        ),
        "manifest_sha256": canonical_json_sha256(manifest),
        "profile_id": str(profile.profile_id),
        "profile_version": int(profile.profile_version),
        "profile_digest": str(profile.profile_digest),
        "policy_digest": str(profile.policy_digest),
        "refined_source": {
            "run_name": source.run_name,
            "run_path": refined_path,
            "manifest_sha256": source.manifest_digest,
            "manifest_payload_digest": refined_payload_digest,
        },
        "raw_source": raw_record,
        "row_count": row_count,
        "component_labels": labels,
        "eye_component_columns": columns,
        "arrays": recorded_arrays,
        "eye_unusable_row_counts": counts,
        "validation": SUBJECT_MASK_QUALITY_EYE_VERDICT_VALIDATION,
        "quality_store": store_identity,
        "refined_source_arrays_verified": verified_refined_arrays,
        "refined_dense_digest_comparison": dense_comparison,
    }
    return {**body, "record_sha256": canonical_json_sha256(body)}


def validate_subject_mask_quality_eye_verdict_record(value: Any) -> dict[str, Any]:
    """Grammar and self-digest of one sealed record (no archive reads)."""

    if not isinstance(value, Mapping) or set(value) != _RECORD_FIELDS:
        raise ValueError("Subject-mask quality eye-verdict record fields are not exact.")
    record = dict(value)
    body = {key: item for key, item in record.items() if key != "record_sha256"}
    if (
        record.get("schema_id") != SUBJECT_MASK_QUALITY_EYE_VERDICT_RECORD_SCHEMA_ID
        or record.get("schema_version")
        != SUBJECT_MASK_QUALITY_EYE_VERDICT_RECORD_SCHEMA_VERSION
        or record.get("run_completion_status") != RUN_STATUS_COMPLETE
        or record.get("validation") != SUBJECT_MASK_QUALITY_EYE_VERDICT_VALIDATION
        or type(record.get("quality_store")) is not str
        or not isinstance(record.get("refined_source_arrays_verified"), list)
        or record.get("record_sha256") != canonical_json_sha256(body)
    ):
        raise ValueError(
            "Subject-mask quality eye-verdict record is unsupported, stale or tampered."
        )
    name = exact_subject_mask_quality_run_name(record.get("run_name"))
    if record.get("run_path") != f"{SUBJECT_MASK_QUALITY_RUNS_FAMILY}/{name}":
        raise ValueError("Subject-mask quality eye-verdict record run path is not exact.")
    labels = record.get("component_labels")
    columns = record.get("eye_component_columns")
    row_count = record.get("row_count")
    if (
        type(row_count) is not int
        or row_count < 0
        or not isinstance(labels, list)
        or not isinstance(columns, Mapping)
        or set(columns) != set(SUBJECT_MASK_QUALITY_EYE_VERDICT_COMPONENTS)
        or any(
            type(columns[component]) is not int
            or not 0 <= columns[component] < len(labels)
            or labels[columns[component]] != component
            for component in SUBJECT_MASK_QUALITY_EYE_VERDICT_COMPONENTS
        )
    ):
        raise ValueError("Subject-mask quality eye-verdict record columns are invalid.")
    arrays = record.get("arrays")
    if not isinstance(arrays, Mapping) or set(arrays) != set(_RECORDED_ARRAYS):
        raise ValueError("Subject-mask quality eye-verdict record arrays are not exact.")
    verdict = arrays[SUBJECT_MASK_QUALITY_EYE_VERDICT_ARRAY]
    if verdict.get("shape") != [row_count, len(labels)] or verdict.get("dtype") != "bool":
        raise ValueError("Subject-mask quality eye-verdict record verdict shape is invalid.")
    _require_strict_record_fields(record)
    return record


def _is_sha256_text(value: Any) -> bool:
    return (
        type(value) is str
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _require_strict_record_fields(record: Mapping[str, Any]) -> None:
    """Exact nested grammar and internal consistency of a sealed record."""

    _require_strict_shared_record_fields(record, kind="eye-verdict")
    counts = record["eye_unusable_row_counts"]
    row_count = record["row_count"]

    def fail(message: str) -> None:
        raise ValueError(f"Subject-mask quality eye-verdict record {message}")

    if not isinstance(counts, Mapping) or set(counts) != {
        "eye_left",
        "eye_right",
        "either_eye",
        "both_eyes",
    } or any(type(value) is not int or not 0 <= value <= row_count for value in counts.values()):
        fail("eye-unusable row counts are not non-negative integers within the row count.")
    left, right = counts["eye_left"], counts["eye_right"]
    either, both = counts["either_eye"], counts["both_eyes"]
    if (
        either != left + right - both
        or both > min(left, right)
        or either < max(left, right)
    ):
        fail("eye-unusable row counts are inconsistent.")


def _require_strict_shared_record_fields(record: Mapping[str, Any], *, kind: str) -> None:
    """Nested grammar of the fields every sealed verdict record shares."""

    def fail(message: str) -> None:
        raise ValueError(f"Subject-mask quality {kind} record {message}")

    row_count = record["row_count"]
    labels = record["component_labels"]
    if any(type(label) is not str or not label for label in labels) or len(set(labels)) != len(labels):
        fail("component labels are not unique strings.")
    if (
        type(record["profile_id"]) is not str
        or not record["profile_id"]
        or type(record["profile_version"]) is not int
        or record["profile_version"] < 1
        or not all(
            _is_sha256_text(record[name])
            for name in (
                "profile_digest",
                "policy_digest",
                "manifest_payload_digest",
                "manifest_sha256",
            )
        )
    ):
        fail("recipe or manifest identity is invalid.")
    version = record["manifest_schema_version"]
    if type(version) is not int or version not in (2, 3, 4):
        fail("manifest schema version is unsupported.")
    for path, entry in record["arrays"].items():
        if (
            not isinstance(entry, Mapping)
            or set(entry) != {"shape", "dtype", "digest_algorithm", "sha256"}
            or entry["digest_algorithm"] != SUBJECT_MASK_QUALITY_ARRAY_DIGEST_ALGORITHM
            or not _is_sha256_text(entry["sha256"])
            or not isinstance(entry["shape"], list)
            or not entry["shape"]
            or entry["shape"][0] != row_count
            or type(entry["dtype"]) is not str
        ):
            fail(f"array declaration for {path!r} is invalid.")
    for path in SUBJECT_MASK_QUALITY_ROW_IDENTITY_ARRAYS:
        if record["arrays"][path]["shape"] != [row_count]:
            fail(f"{path} is not one row-aligned vector.")
    refined = record["refined_source"]
    if (
        not isinstance(refined, Mapping)
        or set(refined) != {"run_name", "run_path", "manifest_sha256", "manifest_payload_digest"}
        or type(refined["run_name"]) is not str
        or not refined["run_name"]
        or "/" in refined["run_name"]
        or refined["run_path"] != f"refined_subject_masks_runs/{refined['run_name']}"
        or not _is_sha256_text(refined["manifest_sha256"])
        or not _is_sha256_text(refined["manifest_payload_digest"])
    ):
        fail("refined source is not exact.")
    raw = record["raw_source"]
    raw_bound = version == SUBJECT_MASK_QUALITY_RAW_BOUND_RUN_MANIFEST_SCHEMA_VERSION
    if (raw is not None) != raw_bound:
        fail("raw source must be present exactly for a raw-bound (version 4) manifest.")
    if raw is not None and (
        not isinstance(raw, Mapping)
        or set(raw) != {"run_name", "run_path", "manifest_sha256", "manifest_payload_digest"}
        or type(raw["run_name"]) is not str
        or not raw["run_name"]
        or "/" in raw["run_name"]
        or raw["run_path"] != f"subject_mask_runs/{raw['run_name']}"
        or not _is_sha256_text(raw["manifest_sha256"])
        or not _is_sha256_text(raw["manifest_payload_digest"])
    ):
        fail("raw source is not exact.")
    store = record["quality_store"]
    if store != QUALITY_STORE_RECORDING_ARCHIVE and not (
        type(store) is str and Path(store).is_absolute() and str(Path(store)) == store
    ):
        fail("quality store is neither the recording archive nor one absolute path.")
    # The admission re-hashes every refined row-identity array, for either
    # source kind, so the list is always the complete one.
    if record["refined_source_arrays_verified"] != list(_REFINED_NARROW_SOURCE_ARRAYS):
        fail("verified refined array list is not every refined row-identity array.")
    comparison = record["refined_dense_digest_comparison"]
    if (
        not isinstance(comparison, Mapping)
        or set(comparison) != _DENSE_COMPARISON_FIELDS
        or comparison["quality_source_digest_algorithm"] not in _DENSE_DIGEST_RULES
        or comparison["refined_manifest_digest_algorithm"] not in _DENSE_DIGEST_RULES
        or not _is_sha256_text(comparison["quality_source_digest"])
        or not _is_sha256_text(comparison["refined_manifest_digest"])
        or comparison["masks_roi_rehashed"] is not False
        or comparison["outcome"] != REFINED_DENSE_DIGEST_EQUAL
    ):
        fail("dense digest comparison is not exact.")
    if (
        comparison["quality_source_digest_algorithm"]
        != comparison["refined_manifest_digest_algorithm"]
        or comparison["quality_source_digest"] != comparison["refined_manifest_digest"]
    ):
        fail("dense digest comparison claims equality it does not show.")


@dataclass(frozen=True)
class SubjectMaskQualityEyeVerdicts:
    """An admitted quality run's eye verdict reader.

    ``record`` is the sealed admission record; ``group`` is the run group the
    verdicts are read from (the live archive, or a staged copy whose payload
    is bound by the caller's own receipt).
    """

    group: Any
    record: Mapping[str, Any]

    @property
    def run_name(self) -> str:
        return str(self.record["run_name"])

    @property
    def run_path(self) -> str:
        return str(self.record["run_path"])

    @property
    def row_count(self) -> int:
        return int(self.record["row_count"])

    @property
    def eye_columns(self) -> tuple[int, int]:
        columns = self.record["eye_component_columns"]
        return int(columns["eye_left"]), int(columns["eye_right"])

    @property
    def verdict_array(self) -> Any:
        return self.group[SUBJECT_MASK_QUALITY_EYE_VERDICT_ARRAY]

    def eye_usable(self, start_row: int, stop_row: int) -> np.ndarray:
        """Rows ``[start_row, stop_row)`` as an owned (rows, 2) bool array."""

        if not 0 <= int(start_row) <= int(stop_row) <= self.row_count:
            raise ValueError("Subject-mask quality verdict rows are out of bounds.")
        block = np.asarray(self.verdict_array[int(start_row) : int(stop_row)], dtype=bool)
        return np.ascontiguousarray(block[:, list(self.eye_columns)])

    def verdict_array_sha256(
        self, *, block_rows: int = SUBJECT_MASK_QUALITY_EYE_VERDICT_BLOCK_ROWS
    ) -> str:
        return _sha256_blocks(self.verdict_array, block_rows=int(block_rows))

    def require_row_identity(
        self,
        *,
        instance_key: Any,
        source_acquisition_frame_index: Any,
        block_rows: int = SUBJECT_MASK_QUALITY_EYE_VERDICT_BLOCK_ROWS,
    ) -> None:
        """Refuse unless the quality rows are exactly the caller's rows, in order."""

        _require_quality_row_identity(
            self.group,
            rows=self.row_count,
            run_path=self.run_path,
            instance_key=instance_key,
            source_acquisition_frame_index=source_acquisition_frame_index,
            block_rows=block_rows,
        )


def _require_quality_row_identity(
    group: Any,
    *,
    rows: int,
    run_path: str,
    instance_key: Any,
    source_acquisition_frame_index: Any,
    block_rows: int,
) -> None:
    """Refuse unless a quality run's rows are exactly the caller's, in order."""

    if (
        int(instance_key.shape[0]) != rows
        or int(source_acquisition_frame_index.shape[0]) != rows
    ):
        raise ValueError(
            f"Subject-mask quality run {run_path} has {rows} rows; the "
            f"consumer has {int(instance_key.shape[0])}."
        )
    quality_keys = group["instance_key"]
    quality_frames = group["source_acquisition_frame_index"]
    quality_rows = group["source_mask_row_ids"]
    for start in range(0, rows, int(block_rows)):
        stop = min(rows, start + int(block_rows))
        if not np.array_equal(
            np.asarray(quality_rows[start:stop], dtype=np.int64),
            np.arange(start, stop, dtype=np.int64),
        ):
            raise ValueError(
                f"Subject-mask quality run {run_path} source_mask_row_ids "
                "do not cover the refined rows once and in order."
            )
        if not np.array_equal(
            np.asarray(quality_keys[start:stop], dtype=np.uint64),
            np.asarray(instance_key[start:stop], dtype=np.uint64),
        ):
            raise ValueError(
                f"Subject-mask quality run {run_path} instance_key differs "
                f"from the consumer's rows in rows [{start}, {stop})."
            )
        if not np.array_equal(
            np.asarray(quality_frames[start:stop], dtype=np.int64),
            np.asarray(source_acquisition_frame_index[start:stop], dtype=np.int64),
        ):
            raise ValueError(
                f"Subject-mask quality run {run_path} "
                "source_acquisition_frame_index differs from the consumer's rows "
                f"in rows [{start}, {stop})."
            )


def resolve_subject_mask_quality_eye_verdicts(
    root: Any,
    run_name: Any,
    *,
    sealed_record: Optional[Mapping[str, Any]] = None,
    validate_live: bool = True,
    quality_store: Any = None,
) -> SubjectMaskQualityEyeVerdicts:
    """Admit (live) or re-open (sealed) one named quality run's eye verdicts.

    ``validate_live=True`` builds the record from the archive with the full
    publication validator; a supplied ``sealed_record`` must then equal it
    exactly (stale or substituted evidence is refused).  ``validate_live=False``
    requires ``sealed_record`` and only checks its grammar, its run name and the
    verdict array's shape and dtype: the caller must bind the payload it reads
    to that record by its own receipt or chunk digests.  Without
    ``quality_store`` it then reads the run from ``root``'s own archive (a
    staged copy may hold a run admitted from a separate store); with one, the
    store must be the one the record names.
    """

    name = exact_subject_mask_quality_run_name(run_name)
    quality_root, _path, store_identity = _open_quality_store(root, quality_store)
    if validate_live:
        record = build_subject_mask_quality_eye_verdict_record(
            root, name, quality_store=quality_store
        )
        if sealed_record is not None and dict(sealed_record) != record:
            raise ValueError(
                f"Subject-mask quality run {SUBJECT_MASK_QUALITY_RUNS_FAMILY}/{name} "
                "differs from its sealed eye-verdict record."
            )
    else:
        if sealed_record is None:
            raise ValueError("A sealed eye-verdict record is required without live validation.")
        record = validate_subject_mask_quality_eye_verdict_record(sealed_record)
        if record["run_name"] != name or (
            quality_store is not None and record["quality_store"] != store_identity
        ):
            raise ValueError(
                "Sealed eye-verdict record names another quality run or store."
            )
        if quality_store is None:
            # Direct (unconsolidated) open: a staged copy's consolidated root
            # metadata need not list a run staged from a separate store.
            path = _local_archive_path(root) / str(record["run_path"])
            if not path.is_dir():
                raise ValueError(f"Subject-mask quality run {record['run_path']} is absent.")
            quality_root = zarr.open_group(
                str(_local_archive_path(root)), mode="r", use_consolidated=False
            )
    group = quality_root.get(str(record["run_path"]))
    if not isinstance(group, zarr.Group):
        raise ValueError(f"Subject-mask quality run {record['run_path']} is absent.")
    verdicts = SubjectMaskQualityEyeVerdicts(group=group, record=record)
    array = verdicts.verdict_array
    if tuple(int(value) for value in array.shape) != tuple(
        record["arrays"][SUBJECT_MASK_QUALITY_EYE_VERDICT_ARRAY]["shape"]
    ) or np.dtype(array.dtype) != np.dtype(bool):
        raise ValueError(
            f"Subject-mask quality {record['run_path']}/"
            f"{SUBJECT_MASK_QUALITY_EYE_VERDICT_ARRAY} shape or dtype differs from "
            "its sealed record."
        )
    return verdicts


class SubjectMaskQualityRunMissingError(ValueError):
    """The quality run (or the separate store) a sealed record names is gone."""


def sealed_subject_mask_quality_run_metadata_errors(
    quality_root: Any, record: Mapping[str, Any], *, subject: str = "eye-mask"
) -> list[str]:
    """Run-level metadata checks of a sealed record against its live run.

    Attributes and array metadata only: the run group exists, is complete,
    its ``run_manifest`` reproduces the record's ``manifest_payload_digest``
    and ``manifest_sha256``, and the verdict array has the recorded shape and
    a bool dtype.  ``["sealed eye-mask quality run is missing"]`` when the
    group is absent.  ``record`` is a sealed verdict record (grammar checked
    by the caller).  ``subject`` names the record kind in the messages
    (``"eye-mask"`` for the eye-verdict record).
    """

    group = quality_root.get(str(record["run_path"]))
    if not isinstance(group, zarr.Group):
        return [f"sealed {subject} quality run is missing"]
    errors: list[str] = []
    manifest = group.attrs.get(SUBJECT_MASK_QUALITY_RUN_MANIFEST_ATTRIBUTE)
    if group.attrs.get(RUN_COMPLETION_STATUS_ATTR) != RUN_STATUS_COMPLETE:
        errors.append(f"sealed {subject} quality run is no longer complete")
    if not isinstance(manifest, Mapping) or (
        manifest.get("payload_digest") != record["manifest_payload_digest"]
        or canonical_json_sha256(dict(manifest)) != record["manifest_sha256"]
    ):
        errors.append(f"{subject} quality run manifest changed")
    verdicts = group.get(SUBJECT_MASK_QUALITY_EYE_VERDICT_ARRAY)
    declared = record["arrays"][SUBJECT_MASK_QUALITY_EYE_VERDICT_ARRAY]
    if verdicts is None or (
        [int(value) for value in verdicts.shape] != declared["shape"]
        or np.dtype(verdicts.dtype) != np.dtype(bool)
    ):
        errors.append(f"{subject} quality verdict array metadata changed")
    return errors


def _member_manifest_errors(
    archive_root: Any,
    binding: Mapping[str, Any],
    *,
    role: str,
) -> tuple[list[str], Optional[dict[str, Any]]]:
    path = str(binding["run_path"])
    group = archive_root.get(path)
    manifest = (
        group.attrs.get(SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE)
        if isinstance(group, zarr.Group)
        else None
    )
    if not isinstance(manifest, Mapping):
        return [f"{role} member {path} has no core run_manifest in the recording"], None
    manifest = dict(manifest)
    try:
        reproduces = (
            canonical_json_sha256(manifest) == binding["manifest_sha256"]
            and manifest.get("payload_digest") == binding["manifest_payload_digest"]
            and canonical_json_sha256(manifest.get("payload"))
            == binding["manifest_payload_digest"]
        )
    except (TypeError, ValueError):
        reproduces = False
    if not reproduces:
        return [
            f"{role} member {path} run_manifest no longer reproduces the sealed digests"
        ], None
    return [], manifest


def validate_live_subject_mask_quality_eye_verdict_record(
    root: Any, record: Mapping[str, Any]
) -> dict[str, Any]:
    """Require the quality run a sealed verdict record names to be that run.

    Metadata level: reads ``zarr.json`` documents only (no array contents),
    so its cost does not depend on the run's row count.  ``root`` is the
    recording archive.  The run is located from the record: inside the
    recording (``quality_store == "recording_archive"``), or in the separate
    store at the absolute path the record seals.  That path *is* the store:
    a separate store that is gone or was moved is refused (the gated run is
    bound to the path), and so is a recorded store that is, or overlaps, the
    recording.  Group attributes are read from direct (unconsolidated)
    metadata, so a run deleted from disk is missing even while a stale
    consolidated map still lists it; the publication validator's
    metadata-declaration comparison then requires the direct and the
    consolidated declarations to match the sealed manifest.

    Refused (``SubjectMaskQualityRunMissingError`` when missing, otherwise
    ``ValueError`` listing every difference): a missing store or run group; a
    run that is not complete, is selector eligible or is named by a family
    selector; a ``run_manifest`` that does not reproduce the record's
    digests; a verdict array whose shape or dtype differs; a refined (and,
    when bound, raw) member manifest in the recording that no longer
    reproduces the digests the record seals; a dense ``masks_roi`` digest
    comparison, recomputed from the live quality and refined manifests,
    that refuses or differs from the record's
    ``refined_dense_digest_comparison``; and the receipt-bound
    publication validator's findings (manifest envelope, source and raw
    manifest bindings, direct/consolidated metadata declarations digest,
    physical array metadata against the storage plan), which it computes
    without reading array contents.

    Not checked: array bytes against their recorded content digests (changed
    verdict bytes pass here); the full admission
    (``resolve_subject_mask_quality_eye_verdicts(validate_live=True)`` or the
    quality driver's ``validate``) re-hashes them.  Returns the record.
    """

    record = validate_subject_mask_quality_eye_verdict_record(record)
    return _validate_live_sealed_quality_run(root, record, subject="eye-mask")


def _validate_live_sealed_quality_run(
    root: Any, record: dict[str, Any], *, subject: str
) -> dict[str, Any]:
    """Metadata-level live checks shared by the sealed verdict records.

    ``record`` has passed its own grammar check and carries the shared run
    identity fields (run name and path, quality store, manifest digests,
    the verdict array declaration, refined and raw sources and the dense
    digest comparison).  See
    :func:`validate_live_subject_mask_quality_eye_verdict_record`.
    """

    archive = _local_archive_path(root).expanduser().resolve()
    store = record["quality_store"]
    if store == QUALITY_STORE_RECORDING_ARCHIVE:
        quality_archive = archive
    else:
        quality_archive = Path(store)
        if not quality_archive.is_dir():
            raise SubjectMaskQualityRunMissingError(
                f"the gated run is bound to quality store {store}, which is absent "
                "(a moved store is not followed)"
            )
        resolved = quality_archive.resolve()
        if resolved == archive or archive in resolved.parents or resolved in archive.parents:
            raise ValueError(
                f"recorded quality store {store} is, or overlaps, the recording "
                f"archive {archive}"
            )
    run_path = str(record["run_path"])
    if not (quality_archive / run_path / "zarr.json").is_file():
        raise SubjectMaskQualityRunMissingError(
            f"{run_path} has no group metadata in "
            + ("the recording" if quality_archive == archive else f"quality store {store}")
        )
    quality_root = zarr.open_group(str(quality_archive), mode="r", use_consolidated=False)
    errors = sealed_subject_mask_quality_run_metadata_errors(
        quality_root, record, subject=subject
    )
    if errors == [f"sealed {subject} quality run is missing"]:
        raise SubjectMaskQualityRunMissingError(f"{run_path} is not a group")
    group = quality_root[run_path]
    if group.attrs.get("stage_selector_eligible") is not False:
        errors.append(f"sealed {subject} quality run is selector eligible")
    family = quality_root.get(SUBJECT_MASK_QUALITY_RUNS_FAMILY)
    naming = sorted(
        name
        for name in _SELECTOR_NAMES
        if isinstance(family, zarr.Group) and family.attrs.get(name) == record["run_name"]
    )
    if naming:
        errors.append(f"family selector(s) {naming} name the sealed {subject} quality run")
    recording_root = (
        quality_root
        if quality_archive == archive
        else zarr.open_group(str(archive), mode="r", use_consolidated=False)
    )
    refined_errors, refined_manifest = _member_manifest_errors(
        recording_root, record["refined_source"], role="refined"
    )
    errors.extend(refined_errors)
    raw_manifest = None
    if record["raw_source"] is not None:
        raw_errors, raw_manifest = _member_manifest_errors(
            recording_root, record["raw_source"], role="raw"
        )
        errors.extend(raw_errors)
    manifest = group.attrs.get(SUBJECT_MASK_QUALITY_RUN_MANIFEST_ATTRIBUTE)
    if not errors and isinstance(manifest, Mapping) and refined_manifest is not None:
        try:
            live_comparison = _refined_dense_digest_comparison(
                quality_source_from_manifest(
                    manifest["payload"]["source_refined_subject_mask_snapshot"]
                ),
                refined_manifest,
            )
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(f"refined masks_roi dense digest comparison refused: {exc}")
        else:
            if live_comparison != record["refined_dense_digest_comparison"]:
                errors.append(
                    "refined masks_roi dense digest comparison differs from the sealed "
                    "record"
                )
    if not errors and isinstance(manifest, Mapping):
        manifest = dict(manifest)
        plans = manifest["payload"].get("storage_plan", {}).get("arrays")

        class _Entry:
            def __init__(self, path: str) -> None:
                self.rule = type("_Rule", (), {"path": path})()

        class _Plans:
            entries = tuple(_Entry(str(item["path"])) for item in plans or ())

        try:
            direct, consolidated = subject_mask_quality_metadata_declaration_maps(
                quality_archive, run_id=str(record["run_name"]), plans=_Plans()
            )
        except (OSError, TypeError, ValueError) as exc:
            errors.append(f"publication metadata declarations unreadable: {exc}")
        else:
            errors.extend(
                f"publication metadata: {error}"
                for error in validate_receipt_bound_subject_mask_quality_publication(
                    manifest,
                    expected_manifest_payload_digest=record["manifest_payload_digest"],
                    direct_metadata_declarations=direct,
                    consolidated_metadata_declarations=consolidated,
                    arrays={},
                    source_manifest=refined_manifest,
                    raw_source_manifest=raw_manifest,
                )
            )
    if errors:
        raise ValueError("; ".join(errors))
    return record


# ---------------------------------------------------------------------------
# Component-generic verdict record (e.g. subject_body for subject shape)
# ---------------------------------------------------------------------------

SUBJECT_MASK_QUALITY_COMPONENT_VERDICT_RECORD_SCHEMA_ID = (
    "palette.subject_mask_quality_component_verdict_record"
)
# Version 2 added ``judged_column`` (null, or the sealed validity column of a
# caller-named observation metric).  No version 1 record was ever persisted
# (no src caller built one); version 1 records are refused, never upgraded.
SUBJECT_MASK_QUALITY_COMPONENT_VERDICT_RECORD_SCHEMA_VERSION = 2
SUBJECT_MASK_QUALITY_JUDGED_ARRAY = "observation_metric_valid"
_JUDGED_COLUMN_FIELDS = frozenset(
    {
        "array",
        "metric_id",
        "metric_version",
        "column",
        "shape",
        "dtype",
        "digest_algorithm",
        "sha256",
        "array_declaration",
        "judged_row_count",
    }
)
# ``judged_metric_id`` left at this default is not checked by the grammar
# validators; ``None`` means "the record must seal no judged column".
_JUDGED_NOT_CHECKED = object()
_COMPONENT_RECORD_FIELDS = frozenset(
    {
        "schema_id",
        "schema_version",
        "component",
        "component_column",
        "run_name",
        "run_path",
        "run_completion_status",
        "manifest_schema_version",
        "manifest_payload_digest",
        "manifest_sha256",
        "profile_id",
        "profile_version",
        "profile_digest",
        "policy_digest",
        "refined_source",
        "raw_source",
        "row_count",
        "component_labels",
        "arrays",
        "verdict_column",
        "component_unusable_row_count",
        "judged_column",
        "validation",
        "quality_store",
        "refined_source_arrays_verified",
        "refined_dense_digest_comparison",
        "record_sha256",
    }
)
# Fields the component record copies, unchanged, from the eye-verdict
# admission it is built on (the same publication validator, refined and raw
# member checks and dense digest comparison).
_SHARED_ADMISSION_FIELDS = (
    "run_name",
    "run_path",
    "run_completion_status",
    "manifest_schema_version",
    "manifest_payload_digest",
    "manifest_sha256",
    "profile_id",
    "profile_version",
    "profile_digest",
    "policy_digest",
    "refined_source",
    "raw_source",
    "row_count",
    "component_labels",
    "arrays",
    "validation",
    "quality_store",
    "refined_source_arrays_verified",
    "refined_dense_digest_comparison",
)

SubjectMaskQualityRecipeIdentity = tuple[str, int, str]


def _admitted_recipe_set(admitted_recipes: Any) -> frozenset[SubjectMaskQualityRecipeIdentity]:
    """The caller's admitted (profile_id, profile_version, policy_digest) set."""

    if isinstance(admitted_recipes, (str, bytes, Mapping)) or admitted_recipes is None:
        raise ValueError(
            "admitted_recipes must be a set of (profile_id, profile_version, "
            "policy_digest) triples."
        )
    entries = []
    for entry in admitted_recipes:
        if (
            not isinstance(entry, tuple)
            or len(entry) != 3
            or type(entry[0]) is not str
            or not entry[0]
            or type(entry[1]) is not int
            or entry[1] < 1
            or not _is_sha256_text(entry[2])
        ):
            raise ValueError(
                f"admitted recipe {entry!r} is not one (profile_id, profile_version, "
                "policy_digest) triple."
            )
        entries.append(entry)
    if not entries:
        raise ValueError("admitted_recipes names no recipe.")
    return frozenset(entries)


def _require_admitted_recipe(
    record: Mapping[str, Any],
    admitted: frozenset[SubjectMaskQualityRecipeIdentity],
    *,
    component: str,
) -> None:
    recipe = (record["profile_id"], record["profile_version"], record["policy_digest"])
    if recipe not in admitted:
        raise ValueError(
            f"Subject-mask quality run {record['run_path']} was made with recipe "
            f"{recipe[0]!r} version {recipe[1]} policy digest {recipe[2]}, which the "
            f"caller does not admit as a {component} verdict "
            f"(admitted: {sorted(admitted)!r})."
        )


def _verdict_column_sha256(
    verdicts: Any, column: int, *, block_rows: int
) -> tuple[str, int]:
    """(sha256 over the column's C-order bool bytes, its count of False rows)."""

    digest = hashlib.sha256()
    rows = int(verdicts.shape[0])
    unusable = 0
    for start in range(0, rows, int(block_rows)):
        block = np.asarray(verdicts[start : min(rows, start + int(block_rows))], dtype=bool)
        values = np.ascontiguousarray(block[:, int(column)])
        unusable += int(np.count_nonzero(~values))
        digest.update(values.view(np.uint8))
    return digest.hexdigest(), unusable


def _judged_metric_request(judged_metric_id: Any) -> Optional[str]:
    if judged_metric_id is None:
        return None
    if type(judged_metric_id) is not str or not judged_metric_id or (
        judged_metric_id != judged_metric_id.strip()
    ):
        raise ValueError(
            "judged_metric_id must be None or one exact observation metric id."
        )
    return judged_metric_id


def _judged_column_entry(
    group: Any,
    admission: Mapping[str, Any],
    metric_id: str,
    *,
    block_rows: int,
) -> dict[str, Any]:
    """Seal ``observation_metric_valid[:, column]`` of one declared metric.

    The column is resolved from the admitted manifest's declared observation
    metrics (the manifest must be the one the admission sealed); the whole
    array's declaration (its manifest digest, checked by the publication
    validator) is recorded beside the column digest computed here.
    """

    run_path = str(admission["run_path"])
    manifest = group.attrs.get(SUBJECT_MASK_QUALITY_RUN_MANIFEST_ATTRIBUTE)
    if not isinstance(manifest, Mapping) or canonical_json_sha256(
        dict(manifest)
    ) != admission["manifest_sha256"]:
        raise ValueError(
            f"Subject-mask quality run {run_path} manifest changed during admission."
        )
    payload = manifest["payload"]
    profile = quality_profile_from_manifest(payload["logical_schema"]["profile"])
    metric_ids = [str(metric.metric_id) for metric in profile.observation_metrics]
    if metric_ids.count(metric_id) != 1:
        raise ValueError(
            f"Subject-mask quality run {run_path} declares no observation metric "
            f"{metric_id!r} (observation metrics: {metric_ids!r})."
        )
    column = metric_ids.index(metric_id)
    definition = profile.observation_metrics[column]
    declaration = payload["logical_content"]["document"]["arrays"][
        SUBJECT_MASK_QUALITY_JUDGED_ARRAY
    ]
    row_count = int(admission["row_count"])
    shape = [int(value) for value in declaration["shape"]]
    if (
        declaration.get("digest_algorithm") != SUBJECT_MASK_QUALITY_ARRAY_DIGEST_ALGORITHM
        or shape != [row_count, len(metric_ids)]
        or str(declaration["dtype"]) != "bool"
    ):
        raise ValueError(
            f"Subject-mask quality {run_path}/{SUBJECT_MASK_QUALITY_JUDGED_ARRAY} "
            "declaration is not one row-aligned bool array over the declared metrics."
        )
    array = group[SUBJECT_MASK_QUALITY_JUDGED_ARRAY]
    if tuple(int(value) for value in array.shape) != tuple(shape) or np.dtype(
        array.dtype
    ) != np.dtype(bool):
        raise ValueError(
            f"Subject-mask quality {run_path}/{SUBJECT_MASK_QUALITY_JUDGED_ARRAY} "
            "shape or dtype differs from its declaration."
        )
    column_digest, not_judged = _verdict_column_sha256(
        array, column, block_rows=int(block_rows)
    )
    return {
        "array": SUBJECT_MASK_QUALITY_JUDGED_ARRAY,
        "metric_id": metric_id,
        "metric_version": int(definition.metric_version),
        "column": column,
        "shape": [row_count],
        "dtype": "bool",
        "digest_algorithm": SUBJECT_MASK_QUALITY_ARRAY_DIGEST_ALGORITHM,
        "sha256": column_digest,
        "array_declaration": {
            "shape": shape,
            "dtype": "bool",
            "digest_algorithm": SUBJECT_MASK_QUALITY_ARRAY_DIGEST_ALGORITHM,
            "sha256": _require_sha256(
                declaration["sha256"],
                name=f"{SUBJECT_MASK_QUALITY_JUDGED_ARRAY} sha256",
            ),
        },
        "judged_row_count": row_count - not_judged,
    }


def build_subject_mask_quality_component_verdict_record(
    root: Any,
    run_name: Any,
    *,
    component: Any,
    admitted_recipes: Any,
    judged_metric_id: Any = None,
    quality_store: Any = None,
    block_rows: int = SUBJECT_MASK_QUALITY_EYE_VERDICT_BLOCK_ROWS,
) -> dict[str, Any]:
    """Admit one named quality run's verdicts for one component and seal them.

    The admission is the eye-verdict admission
    (:func:`build_subject_mask_quality_eye_verdict_record`, unchanged: the
    publication validator, refined and raw member checks, refined
    row-identity re-hash, dense digest comparison); every subject_v1_lr
    quality run carries both eye components, so a component registry
    without them is refused there.  On top, refused: a ``component`` that is
    not one of the run's component labels, and a run whose
    (profile_id, profile_version, policy_digest) is not in the caller's
    ``admitted_recipes`` (the caller decides which recipes define a verdict
    for its component; this module applies no recipe policy).

    The record seals the run identity, the recipe, the refined (and raw)
    source, the row identity arrays (``instance_key``,
    ``source_acquisition_frame_index``, ``source_mask_row_ids``: dtype,
    shape and sha256), the whole ``proposed_component_usable`` declaration
    and the sha256 of the requested component's column, computed here from
    the admitted array.

    ``judged_metric_id`` (record version 2): ``None`` seals
    ``judged_column: null``.  Otherwise it must name exactly one observation
    metric the run's profile declares (refused if not), and the record seals
    ``judged_column``: ``observation_metric_valid`` (whose whole-array
    declaration is recorded too), the metric id and version, its column,
    shape, dtype, the sha256 of that bool column and its count of valid
    ("judged") rows.  This module does not decide what validity means; the
    recipe's policy does (for example body-containment version 2's
    ``present_organs_mostly_outside_subject_body_count``).
    """

    if type(component) is not str or not component:
        raise ValueError("A subject-mask quality component must be one exact label.")
    metric_id = _judged_metric_request(judged_metric_id)
    admitted = _admitted_recipe_set(admitted_recipes)
    admission = build_subject_mask_quality_eye_verdict_record(
        root, run_name, quality_store=quality_store, block_rows=block_rows
    )
    labels = list(admission["component_labels"])
    if component not in labels:
        raise ValueError(
            f"Subject-mask quality run {admission['run_path']} has no component "
            f"{component!r} (components: {labels!r})."
        )
    _require_admitted_recipe(admission, admitted, component=component)
    column = labels.index(component)
    quality_root, _path, _identity = _open_quality_store(root, quality_store)
    group = quality_root[str(admission["run_path"])]
    column_digest, unusable = _verdict_column_sha256(
        group[SUBJECT_MASK_QUALITY_EYE_VERDICT_ARRAY], column, block_rows=int(block_rows)
    )
    body = {
        "schema_id": SUBJECT_MASK_QUALITY_COMPONENT_VERDICT_RECORD_SCHEMA_ID,
        "schema_version": SUBJECT_MASK_QUALITY_COMPONENT_VERDICT_RECORD_SCHEMA_VERSION,
        "component": component,
        "component_column": column,
        **{field: admission[field] for field in _SHARED_ADMISSION_FIELDS},
        "verdict_column": {
            "array": SUBJECT_MASK_QUALITY_EYE_VERDICT_ARRAY,
            "component": component,
            "column": column,
            "shape": [int(admission["row_count"])],
            "dtype": "bool",
            "digest_algorithm": SUBJECT_MASK_QUALITY_ARRAY_DIGEST_ALGORITHM,
            "sha256": column_digest,
        },
        "component_unusable_row_count": unusable,
        "judged_column": (
            None
            if metric_id is None
            else _judged_column_entry(
                group, admission, metric_id, block_rows=int(block_rows)
            )
        ),
    }
    return {**body, "record_sha256": canonical_json_sha256(body)}


def _require_judged_column_grammar(record: Mapping[str, Any]) -> None:
    entry = record.get("judged_column")
    if entry is None:
        return
    row_count = record["row_count"]

    def fail() -> None:
        raise ValueError(
            "Subject-mask quality component-verdict record judged column is not exact."
        )

    if not isinstance(entry, Mapping) or set(entry) != _JUDGED_COLUMN_FIELDS:
        fail()
    declaration = entry["array_declaration"]
    if (
        entry["array"] != SUBJECT_MASK_QUALITY_JUDGED_ARRAY
        or type(entry["metric_id"]) is not str
        or not entry["metric_id"]
        or type(entry["metric_version"]) is not int
        or entry["metric_version"] < 1
        or type(entry["column"]) is not int
        or entry["shape"] != [row_count]
        or entry["dtype"] != "bool"
        or entry["digest_algorithm"] != SUBJECT_MASK_QUALITY_ARRAY_DIGEST_ALGORITHM
        or not _is_sha256_text(entry["sha256"])
        or type(entry["judged_row_count"]) is not int
        or not 0 <= entry["judged_row_count"] <= row_count
        or not isinstance(declaration, Mapping)
        or set(declaration) != {"shape", "dtype", "digest_algorithm", "sha256"}
        or not isinstance(declaration["shape"], list)
        or len(declaration["shape"]) != 2
        or declaration["shape"][0] != row_count
        or type(declaration["shape"][1]) is not int
        or not 0 <= entry["column"] < declaration["shape"][1]
        or declaration["dtype"] != "bool"
        or declaration["digest_algorithm"] != SUBJECT_MASK_QUALITY_ARRAY_DIGEST_ALGORITHM
        or not _is_sha256_text(declaration["sha256"])
    ):
        fail()


def _require_judged_metric(record: Mapping[str, Any], judged_metric_id: Any) -> None:
    """Refuse a record sealed for another judged metric than requested."""

    if judged_metric_id is _JUDGED_NOT_CHECKED:
        return
    requested = _judged_metric_request(judged_metric_id)
    entry = record["judged_column"]
    sealed = None if entry is None else entry["metric_id"]
    if sealed != requested:
        raise ValueError(
            f"Subject-mask quality component-verdict record seals judged metric "
            f"{sealed!r}, not {requested!r}."
        )


def validate_subject_mask_quality_component_verdict_record(
    value: Any,
    *,
    component: Any = None,
    admitted_recipes: Any = None,
    judged_metric_id: Any = _JUDGED_NOT_CHECKED,
) -> dict[str, Any]:
    """Grammar and self-digest of one sealed component record (no archive reads).

    With ``component`` the record must be for that component; with
    ``admitted_recipes`` its recipe must be one of them; with
    ``judged_metric_id`` (``None`` included: then no judged column may be
    sealed) its judged column must be for exactly that metric.  Only record
    version 2 is accepted; a version 1 record is refused.
    """

    if not isinstance(value, Mapping) or set(value) != _COMPONENT_RECORD_FIELDS:
        raise ValueError(
            "Subject-mask quality component-verdict record fields are not exact."
        )
    record = dict(value)
    body = {key: item for key, item in record.items() if key != "record_sha256"}
    try:
        digest = canonical_json_sha256(body)
    except (TypeError, ValueError):
        digest = None
    if (
        record.get("schema_id") != SUBJECT_MASK_QUALITY_COMPONENT_VERDICT_RECORD_SCHEMA_ID
        or record.get("schema_version")
        != SUBJECT_MASK_QUALITY_COMPONENT_VERDICT_RECORD_SCHEMA_VERSION
        or record.get("run_completion_status") != RUN_STATUS_COMPLETE
        or record.get("validation") != SUBJECT_MASK_QUALITY_EYE_VERDICT_VALIDATION
        or type(record.get("quality_store")) is not str
        or not isinstance(record.get("refined_source_arrays_verified"), list)
        or record.get("record_sha256") != digest
    ):
        raise ValueError(
            "Subject-mask quality component-verdict record is unsupported, stale or "
            "tampered."
        )
    name = exact_subject_mask_quality_run_name(record.get("run_name"))
    if record.get("run_path") != f"{SUBJECT_MASK_QUALITY_RUNS_FAMILY}/{name}":
        raise ValueError(
            "Subject-mask quality component-verdict record run path is not exact."
        )
    labels = record.get("component_labels")
    row_count = record.get("row_count")
    label = record.get("component")
    column = record.get("component_column")
    if (
        type(row_count) is not int
        or row_count < 0
        or not isinstance(labels, list)
        or type(label) is not str
        or type(column) is not int
        or not 0 <= column < len(labels)
        or labels[column] != label
    ):
        raise ValueError(
            "Subject-mask quality component-verdict record component column is invalid."
        )
    arrays = record.get("arrays")
    if not isinstance(arrays, Mapping) or set(arrays) != set(_RECORDED_ARRAYS):
        raise ValueError(
            "Subject-mask quality component-verdict record arrays are not exact."
        )
    verdict = arrays[SUBJECT_MASK_QUALITY_EYE_VERDICT_ARRAY]
    if verdict.get("shape") != [row_count, len(labels)] or verdict.get("dtype") != "bool":
        raise ValueError(
            "Subject-mask quality component-verdict record verdict shape is invalid."
        )
    expected_column = {
        "array": SUBJECT_MASK_QUALITY_EYE_VERDICT_ARRAY,
        "component": label,
        "column": column,
        "shape": [row_count],
        "dtype": "bool",
        "digest_algorithm": SUBJECT_MASK_QUALITY_ARRAY_DIGEST_ALGORITHM,
    }
    column_entry = record.get("verdict_column")
    if (
        not isinstance(column_entry, Mapping)
        or set(column_entry) != {*expected_column, "sha256"}
        or {key: column_entry[key] for key in expected_column} != expected_column
        or not _is_sha256_text(column_entry["sha256"])
    ):
        raise ValueError(
            "Subject-mask quality component-verdict record verdict column is not exact."
        )
    unusable = record.get("component_unusable_row_count")
    if type(unusable) is not int or not 0 <= unusable <= row_count:
        raise ValueError(
            "Subject-mask quality component-verdict record unusable row count is invalid."
        )
    _require_judged_column_grammar(record)
    _require_strict_shared_record_fields(record, kind="component-verdict")
    if component is not None and label != component:
        raise ValueError(
            f"Subject-mask quality component-verdict record is for component "
            f"{label!r}, not {component!r}."
        )
    if admitted_recipes is not None:
        _require_admitted_recipe(
            record, _admitted_recipe_set(admitted_recipes), component=label
        )
    _require_judged_metric(record, judged_metric_id)
    return record


@dataclass(frozen=True)
class SubjectMaskQualityComponentVerdicts:
    """An admitted quality run's verdict reader for one component."""

    group: Any
    record: Mapping[str, Any]

    @property
    def component(self) -> str:
        return str(self.record["component"])

    @property
    def column(self) -> int:
        return int(self.record["component_column"])

    @property
    def run_path(self) -> str:
        return str(self.record["run_path"])

    @property
    def row_count(self) -> int:
        return int(self.record["row_count"])

    @property
    def verdict_array(self) -> Any:
        return self.group[SUBJECT_MASK_QUALITY_EYE_VERDICT_ARRAY]

    def usable(self, start_row: int, stop_row: int) -> np.ndarray:
        """Rows ``[start_row, stop_row)`` of the component's verdict, owned bool."""

        if not 0 <= int(start_row) <= int(stop_row) <= self.row_count:
            raise ValueError("Subject-mask quality verdict rows are out of bounds.")
        block = np.asarray(self.verdict_array[int(start_row) : int(stop_row)], dtype=bool)
        return np.ascontiguousarray(block[:, self.column])

    def verdict_column_sha256(
        self, *, block_rows: int = SUBJECT_MASK_QUALITY_EYE_VERDICT_BLOCK_ROWS
    ) -> str:
        return _verdict_column_sha256(
            self.verdict_array, self.column, block_rows=int(block_rows)
        )[0]

    def require_verdict_column_digest(
        self, *, block_rows: int = SUBJECT_MASK_QUALITY_EYE_VERDICT_BLOCK_ROWS
    ) -> None:
        """Refuse unless the stored column still has the sealed digest."""

        if self.verdict_column_sha256(block_rows=block_rows) != (
            self.record["verdict_column"]["sha256"]
        ):
            raise ValueError(
                f"Subject-mask quality run {self.run_path} {self.component} verdict "
                "column differs from its sealed digest."
            )

    @property
    def judged_metric_id(self) -> Optional[str]:
        """The observation metric whose validity column was sealed, if any."""

        entry = self.record["judged_column"]
        return None if entry is None else str(entry["metric_id"])

    def _judged_entry(self) -> Mapping[str, Any]:
        entry = self.record["judged_column"]
        if entry is None:
            raise ValueError(
                f"Subject-mask quality run {self.run_path} component-verdict record "
                "seals no judged column; admit it with judged_metric_id=."
            )
        return entry

    @property
    def judged_array(self) -> Any:
        return self.group[str(self._judged_entry()["array"])]

    def judged(self, start_row: int, stop_row: int) -> np.ndarray:
        """Rows ``[start_row, stop_row)`` of the sealed judged column, owned bool.

        True where the named observation metric is valid (the recipe judged
        the row); refused when the record seals no judged column.
        """

        column = int(self._judged_entry()["column"])
        if not 0 <= int(start_row) <= int(stop_row) <= self.row_count:
            raise ValueError("Subject-mask quality judged rows are out of bounds.")
        block = np.asarray(self.judged_array[int(start_row) : int(stop_row)], dtype=bool)
        return np.ascontiguousarray(block[:, column])

    def judged_column_sha256(
        self, *, block_rows: int = SUBJECT_MASK_QUALITY_EYE_VERDICT_BLOCK_ROWS
    ) -> str:
        return _verdict_column_sha256(
            self.judged_array,
            int(self._judged_entry()["column"]),
            block_rows=int(block_rows),
        )[0]

    def require_judged_column_digest(
        self, *, block_rows: int = SUBJECT_MASK_QUALITY_EYE_VERDICT_BLOCK_ROWS
    ) -> None:
        """Refuse unless the stored judged column still has the sealed digest."""

        entry = self._judged_entry()
        if self.judged_column_sha256(block_rows=block_rows) != entry["sha256"]:
            raise ValueError(
                f"Subject-mask quality run {self.run_path} judged column "
                f"({entry['metric_id']}) differs from its sealed digest."
            )

    def require_row_identity(
        self,
        *,
        instance_key: Any,
        source_acquisition_frame_index: Any,
        block_rows: int = SUBJECT_MASK_QUALITY_EYE_VERDICT_BLOCK_ROWS,
    ) -> None:
        """Refuse unless the quality rows are exactly the caller's rows, in order."""

        _require_quality_row_identity(
            self.group,
            rows=self.row_count,
            run_path=self.run_path,
            instance_key=instance_key,
            source_acquisition_frame_index=source_acquisition_frame_index,
            block_rows=block_rows,
        )


def resolve_subject_mask_quality_component_verdicts(
    root: Any,
    run_name: Any,
    *,
    component: Any,
    admitted_recipes: Any,
    judged_metric_id: Any = None,
    sealed_record: Optional[Mapping[str, Any]] = None,
    validate_live: bool = True,
    quality_store: Any = None,
) -> SubjectMaskQualityComponentVerdicts:
    """Admit (live) or re-open (sealed) one named quality run's component verdicts.

    Same contract as :func:`resolve_subject_mask_quality_eye_verdicts`:
    ``validate_live=True`` builds the record with the full admission and a
    supplied ``sealed_record`` must equal it exactly; ``validate_live=False``
    requires ``sealed_record`` and checks its grammar, component, admitted
    recipe, run name and the verdict array's shape and dtype only (the caller
    binds the payload it reads, e.g. with
    :meth:`SubjectMaskQualityComponentVerdicts.require_verdict_column_digest`
    and ``require_judged_column_digest``).

    ``judged_metric_id`` is exact in both modes: the record must seal the
    judged column of that metric, or none when it is ``None``.
    """

    name = exact_subject_mask_quality_run_name(run_name)
    quality_root, _path, store_identity = _open_quality_store(root, quality_store)
    if validate_live:
        record = build_subject_mask_quality_component_verdict_record(
            root,
            name,
            component=component,
            admitted_recipes=admitted_recipes,
            judged_metric_id=judged_metric_id,
            quality_store=quality_store,
        )
        if sealed_record is not None and dict(sealed_record) != record:
            raise ValueError(
                f"Subject-mask quality run {SUBJECT_MASK_QUALITY_RUNS_FAMILY}/{name} "
                "differs from its sealed component-verdict record."
            )
    else:
        if sealed_record is None:
            raise ValueError(
                "A sealed component-verdict record is required without live validation."
            )
        record = validate_subject_mask_quality_component_verdict_record(
            sealed_record,
            component=component,
            admitted_recipes=admitted_recipes,
            judged_metric_id=judged_metric_id,
        )
        if record["run_name"] != name or (
            quality_store is not None and record["quality_store"] != store_identity
        ):
            raise ValueError(
                "Sealed component-verdict record names another quality run or store."
            )
        if quality_store is None:
            path = _local_archive_path(root) / str(record["run_path"])
            if not path.is_dir():
                raise ValueError(f"Subject-mask quality run {record['run_path']} is absent.")
            quality_root = zarr.open_group(
                str(_local_archive_path(root)), mode="r", use_consolidated=False
            )
    group = quality_root.get(str(record["run_path"]))
    if not isinstance(group, zarr.Group):
        raise ValueError(f"Subject-mask quality run {record['run_path']} is absent.")
    verdicts = SubjectMaskQualityComponentVerdicts(group=group, record=record)
    array = verdicts.verdict_array
    if tuple(int(value) for value in array.shape) != tuple(
        record["arrays"][SUBJECT_MASK_QUALITY_EYE_VERDICT_ARRAY]["shape"]
    ) or np.dtype(array.dtype) != np.dtype(bool):
        raise ValueError(
            f"Subject-mask quality {record['run_path']}/"
            f"{SUBJECT_MASK_QUALITY_EYE_VERDICT_ARRAY} shape or dtype differs from "
            "its sealed record."
        )
    judged = record["judged_column"]
    if judged is not None:
        judged_array = group.get(str(judged["array"]))
        if judged_array is None or tuple(
            int(value) for value in judged_array.shape
        ) != tuple(judged["array_declaration"]["shape"]) or np.dtype(
            judged_array.dtype
        ) != np.dtype(bool):
            raise ValueError(
                f"Subject-mask quality {record['run_path']}/{judged['array']} shape "
                "or dtype differs from its sealed record."
            )
    return verdicts


def validate_live_subject_mask_quality_component_verdict_record(
    root: Any,
    record: Mapping[str, Any],
    *,
    admitted_recipes: Any,
    judged_metric_id: Any = _JUDGED_NOT_CHECKED,
) -> dict[str, Any]:
    """Require the quality run a sealed component record names to be that run.

    The metadata-level checks of
    :func:`validate_live_subject_mask_quality_eye_verdict_record` (same
    refusals; ``SubjectMaskQualityRunMissingError`` for a missing store or
    run), after the record's grammar, self-digest and admitted recipe.  Not
    checked: array bytes (the full admission, or
    ``require_verdict_column_digest``, re-hashes them).  Returns the record.
    """

    record = validate_subject_mask_quality_component_verdict_record(
        record, admitted_recipes=admitted_recipes, judged_metric_id=judged_metric_id
    )
    return _validate_live_sealed_quality_run(root, record, subject="subject-mask")


__all__ = [
    "QUALITY_STORE_RECORDING_ARCHIVE",
    "REFINED_DENSE_DIGEST_EQUAL",
    "SUBJECT_MASK_QUALITY_COMPONENT_VERDICT_RECORD_SCHEMA_ID",
    "SUBJECT_MASK_QUALITY_COMPONENT_VERDICT_RECORD_SCHEMA_VERSION",
    "SUBJECT_MASK_QUALITY_EYE_VERDICT_ARRAY",
    "SUBJECT_MASK_QUALITY_EYE_VERDICT_COMPONENTS",
    "SUBJECT_MASK_QUALITY_EYE_VERDICT_RECORD_SCHEMA_ID",
    "SUBJECT_MASK_QUALITY_EYE_VERDICT_RECORD_SCHEMA_VERSION",
    "SUBJECT_MASK_QUALITY_JUDGED_ARRAY",
    "SUBJECT_MASK_QUALITY_ROW_IDENTITY_ARRAYS",
    "SUBJECT_MASK_QUALITY_RUNS_FAMILY",
    "SubjectMaskQualityComponentVerdicts",
    "SubjectMaskQualityEyeVerdicts",
    "SubjectMaskQualityRunMissingError",
    "build_subject_mask_quality_component_verdict_record",
    "build_subject_mask_quality_eye_verdict_record",
    "exact_subject_mask_quality_run_name",
    "resolve_subject_mask_quality_component_verdicts",
    "resolve_subject_mask_quality_store_path",
    "resolve_subject_mask_quality_eye_verdicts",
    "sealed_subject_mask_quality_run_metadata_errors",
    "validate_live_subject_mask_quality_component_verdict_record",
    "validate_live_subject_mask_quality_eye_verdict_record",
    "validate_subject_mask_quality_component_verdict_record",
    "validate_subject_mask_quality_eye_verdict_record",
]
