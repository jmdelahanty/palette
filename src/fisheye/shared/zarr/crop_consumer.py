"""Small consumer binding for strict, current signed, and historical crop runs.

The future-facing identity is the validated immutable run manifest. Maintained
acquisition crop-video sources that have not adopted that envelope use a
distinct signed-current profile. Historical ``crop_signature``/``crop_revision``
pairs remain readable through an explicitly labelled compatibility profile;
they are never synthesized for strict runs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping

import numpy as np

from fisheye.shared.orange_crop_compression import crop_run_source_compression
from fisheye.shared.roi_pixel_contract import (
    CropRunDeclaredStateRefusal,
    SOURCE_PIXELS_ACQUISITION_CROP_VIDEO,
    SOURCE_PIXELS_HYBRID_ACQUISITION_FULL_FRAME,
    SOURCE_PIXELS_RAW_CAMERA_VIDEO,
    normalize_pixel_contract,
    orange_mono_pynvvc_luma_hybrid_pixel_contract,
    orange_mono_pynvvc_luma_pixel_contract,
)
from fisheye.shared.row_source_signature import (
    RowSourceSignatureSpec,
    load_row_source_signature_spec,
)
from fisheye.shared.zarr.crop_manifest import (
    CROP_RUN_MANIFEST_ATTRIBUTE,
    CROP_RUN_MANIFEST_SCHEMA_ID,
    crop_geometry_policy_from_manifest,
    validate_crop_run_manifest,
)
from fisheye.shared.zarr.crop_pixel_authority import (
    CROP_SOURCE_VIDEO_DECODE_PROFILE,
)
from fisheye.shared.zarr.manifest_digest import canonical_json_bytes
from fisheye.shared.training_export_source_digest import ReadNotingGroup
from fisheye.shared.zarr.training_crop_materialization import (
    ROW_EVIDENCE_CONFLICT,
    SAMPLED_ACQUISITION_CROP_HYBRID_MATERIALIZATION_PROVIDER,
    sampled_acquisition_crop_named_rows,
    sampled_acquisition_crop_row_pixel_contract,
)

if TYPE_CHECKING:
    from fisheye.shared.training_export_source_digest import SourceReadView


CROP_RUN_REFERENCE_SCHEMA_ID = "palette.crop_geometry.run_reference"
CROP_RUN_REFERENCE_SCHEMA_VERSION = 1
CROP_RUN_REFERENCE_STRICT_PROFILE = "immutable_run_manifest_v1"
CROP_RUN_REFERENCE_SIGNED_PROFILE = "signed_current_source_v1"
CROP_RUN_REFERENCE_LEGACY_PROFILE = "legacy_signature_revision_v1"
CROP_RUN_REFERENCE_UNVERSIONED_LEGACY_PROFILE = "legacy_unversioned_run_name_v1"


def _required_run_id(value: object) -> str:
    run_id = str(value).strip()
    if not run_id or run_id != value or "/" in run_id:
        raise ValueError("Crop run_id must be one exact nonempty group name.")
    return run_id


def _strict_manifest(
    crop_group: Any,
    *,
    run_id: str,
) -> Mapping[str, Any] | None:
    manifest = crop_group.attrs.get(CROP_RUN_MANIFEST_ATTRIBUTE)
    if manifest is None:
        return None
    if not isinstance(manifest, Mapping):
        raise CropRunDeclaredStateRefusal("Crop run_manifest must be an object when present.")
    errors = validate_crop_run_manifest(manifest)
    if errors:
        raise CropRunDeclaredStateRefusal("Invalid crop run_manifest: " + "; ".join(errors))
    payload = manifest["payload"]
    if payload["run_id"] != run_id:
        raise CropRunDeclaredStateRefusal("Crop run group name differs from run_manifest run_id.")
    return manifest


def build_crop_run_reference(
    crop_group: Any,
    *,
    run_id: str,
    allow_unversioned_legacy: bool = False,
) -> dict[str, object]:
    """Bind one crop run without weakening strict identity to legacy attrs."""

    normalized_run_id = _required_run_id(run_id)
    manifest = _strict_manifest(crop_group, run_id=normalized_run_id)
    if manifest is not None:
        logical_content = manifest["payload"]["logical_content"]
        reference: dict[str, object] = {
            "schema_id": CROP_RUN_REFERENCE_SCHEMA_ID,
            "schema_version": CROP_RUN_REFERENCE_SCHEMA_VERSION,
            "profile": CROP_RUN_REFERENCE_STRICT_PROFILE,
            "run_id": normalized_run_id,
            "run_manifest_schema_id": CROP_RUN_MANIFEST_SCHEMA_ID,
            "run_manifest_schema_version": manifest["schema_version"],
            "run_manifest_digest": manifest["payload_digest"],
            "logical_content_digest": logical_content["digest"],
        }
        canonical_json_bytes(reference)
        return reference

    signature = crop_group.attrs.get("crop_signature")
    revision = crop_group.attrs.get("crop_revision")
    if signature is None or signature == "" or revision is None or revision == "":
        if allow_unversioned_legacy:
            reference = {
                "schema_id": CROP_RUN_REFERENCE_SCHEMA_ID,
                "schema_version": CROP_RUN_REFERENCE_SCHEMA_VERSION,
                "profile": CROP_RUN_REFERENCE_UNVERSIONED_LEGACY_PROFILE,
                "run_id": normalized_run_id,
                "observed_crop_signature": signature,
                "observed_crop_revision": revision,
            }
            canonical_json_bytes(reference)
            return reference
        raise ValueError(
            "Crop run requires a valid immutable run_manifest or a signed "
            "crop_signature/crop_revision pair. Unversioned historical runs "
            "require explicit compatibility opt-in."
        )
    source_contract = authoritative_crop_roi_pixel_contract(
        crop_group,
        run_id=normalized_run_id,
    )
    reference = {
        "schema_id": CROP_RUN_REFERENCE_SCHEMA_ID,
        "schema_version": CROP_RUN_REFERENCE_SCHEMA_VERSION,
        "profile": (
            CROP_RUN_REFERENCE_SIGNED_PROFILE
            if source_contract is not None
            else CROP_RUN_REFERENCE_LEGACY_PROFILE
        ),
        "run_id": normalized_run_id,
        "crop_signature": signature,
        "crop_revision": revision,
    }
    canonical_json_bytes(reference)
    return reference


def validate_crop_run_reference(value: object) -> dict[str, object]:
    """Validate and return a canonical detached crop-run reference."""

    if not isinstance(value, Mapping):
        raise ValueError("Crop run reference must be an object.")
    reference = dict(value)
    if (
        reference.get("schema_id") != CROP_RUN_REFERENCE_SCHEMA_ID
        or reference.get("schema_version") != CROP_RUN_REFERENCE_SCHEMA_VERSION
    ):
        raise ValueError("Crop run reference schema identity mismatch.")
    run_id = _required_run_id(reference.get("run_id"))
    profile = reference.get("profile")
    if profile == CROP_RUN_REFERENCE_STRICT_PROFILE:
        expected = {
            "schema_id",
            "schema_version",
            "profile",
            "run_id",
            "run_manifest_schema_id",
            "run_manifest_schema_version",
            "run_manifest_digest",
            "logical_content_digest",
        }
        if set(reference) != expected:
            raise ValueError("Strict crop run reference has an unexpected field set.")
        if reference["run_manifest_schema_id"] != CROP_RUN_MANIFEST_SCHEMA_ID:
            raise ValueError("Strict crop run reference manifest schema mismatch.")
        for field in ("run_manifest_digest", "logical_content_digest"):
            digest = reference.get(field)
            if (
                not isinstance(digest, str)
                or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)
            ):
                raise ValueError(f"Strict crop run reference {field} is not SHA-256.")
        if type(reference.get("run_manifest_schema_version")) is not int:
            raise ValueError("Strict crop manifest schema version must be an integer.")
    elif profile in {
        CROP_RUN_REFERENCE_SIGNED_PROFILE,
        CROP_RUN_REFERENCE_LEGACY_PROFILE,
    }:
        expected = {
            "schema_id",
            "schema_version",
            "profile",
            "run_id",
            "crop_signature",
            "crop_revision",
        }
        label = "Signed current" if profile == CROP_RUN_REFERENCE_SIGNED_PROFILE else "Legacy"
        if set(reference) != expected:
            raise ValueError(f"{label} crop run reference has an unexpected field set.")
        if reference.get("crop_signature") in (None, "") or reference.get(
            "crop_revision"
        ) in (None, ""):
            raise ValueError(f"{label} crop run reference is incomplete.")
    elif profile == CROP_RUN_REFERENCE_UNVERSIONED_LEGACY_PROFILE:
        expected = {
            "schema_id",
            "schema_version",
            "profile",
            "run_id",
            "observed_crop_signature",
            "observed_crop_revision",
        }
        if set(reference) != expected:
            raise ValueError("Unversioned legacy crop reference has an unexpected field set.")
    else:
        raise ValueError(f"Unsupported crop run reference profile {profile!r}.")
    if reference["run_id"] != run_id:
        raise ValueError("Crop run reference run_id is not canonical.")
    canonical_json_bytes(reference)
    return reference


def strict_crop_fixed_roi_shape(
    crop_group: Any,
    *,
    run_id: str,
) -> tuple[int, int] | None:
    """Return ``(height, width)`` from a strict fixed-size policy, if present."""

    normalized_run_id = _required_run_id(run_id)
    manifest = _strict_manifest(crop_group, run_id=normalized_run_id)
    if manifest is None:
        return None
    policy = crop_geometry_policy_from_manifest(manifest["payload"]["logical_schema"]["crop_policy"])
    if policy.fixed_size_wh is None:
        return None
    width, height = policy.fixed_size_wh
    return int(height), int(width)


def strict_crop_source_frame_shape(
    crop_group: Any,
    *,
    run_id: str,
) -> tuple[int, int] | None:
    """Return ``(height, width)`` from strict source-pixel authority."""

    dimensions = strict_crop_source_dimensions(crop_group, run_id=run_id)
    if dimensions is None:
        return None
    _, height, width = dimensions
    return height, width


def strict_crop_source_dimensions(
    crop_group: Any,
    *,
    run_id: str,
) -> tuple[int, int, int] | None:
    """Return ``(n_frames, height, width)`` from strict pixel authority."""

    normalized_run_id = _required_run_id(run_id)
    manifest = _strict_manifest(crop_group, run_id=normalized_run_id)
    if manifest is None:
        return None
    pixel_authority = manifest["payload"]["source_pixel_authority"]
    return (
        int(pixel_authority["n_frames"]),
        int(pixel_authority["source_height"]),
        int(pixel_authority["source_width"]),
    )


def strict_crop_row_source_signature_spec(
    crop_group: Any,
    *,
    run_id: str,
) -> RowSourceSignatureSpec | None:
    """Return the exact strict crop row-signature spec, if one is present."""

    normalized_run_id = _required_run_id(run_id)
    manifest = _strict_manifest(crop_group, run_id=normalized_run_id)
    if manifest is None:
        return None
    row_signature = manifest["payload"].get("row_signature")
    if not isinstance(row_signature, Mapping):
        raise ValueError("Strict crop manifest row_signature must be an object.")
    if row_signature.get("array_path") != "source_row_signature":
        raise ValueError("Strict crop row signature binds the wrong array path.")
    spec = load_row_source_signature_spec(row_signature, prefix="")
    live_signature = crop_group.attrs.get("row_signature")
    if not isinstance(live_signature, Mapping) or dict(live_signature) != dict(row_signature):
        raise ValueError("Strict crop run row_signature attribute differs from its manifest.")
    return spec


def strict_crop_required_roi_pixel_contract(
    crop_group: Any,
    *,
    run_id: str,
) -> dict[str, Any] | None:
    """Return the only model-facing pixel contract allowed by a strict run."""

    normalized_run_id = _required_run_id(run_id)
    manifest = _strict_manifest(crop_group, run_id=normalized_run_id)
    if manifest is None:
        return None
    authority = manifest["payload"].get("source_pixel_authority")
    if not isinstance(authority, Mapping):
        raise CropRunDeclaredStateRefusal("Strict crop source_pixel_authority must be an object.")
    authority_id = str(authority.get("authority_id") or "")
    expected_suffix = f"#decode={CROP_SOURCE_VIDEO_DECODE_PROFILE}"
    if not authority_id.endswith(expected_suffix):
        raise CropRunDeclaredStateRefusal(
            "Strict crop source pixel authority uses an unsupported decode profile."
        )
    live_authority = crop_group.attrs.get("source_pixel_authority")
    if not isinstance(live_authority, Mapping) or dict(live_authority) != dict(authority):
        raise CropRunDeclaredStateRefusal(
            "Strict crop run source_pixel_authority attribute differs from its manifest."
        )
    return orange_mono_pynvvc_luma_pixel_contract(
        source_pixels=SOURCE_PIXELS_RAW_CAMERA_VIDEO,
    )


def authoritative_crop_roi_pixel_contract(
    crop_group: Any,
    *,
    run_id: str,
) -> dict[str, Any] | None:
    """Return the exact contract for a current authoritative pixel source.

    Strict crop-v2 geometry currently binds the full-frame camera video.
    Acquisition crop-video runs are an independent current source profile and
    bind their already-cropped video frames.  A reviewed training crop run of
    the acquisition-hybrid provider binds that same contract only when its
    persisted evidence shows every stored row is crop-video PyNvVC luma from an
    admitted compression, lossless or constant QP
    (``sampled_acquisition_crop_roi_pixel_contract``).  Older or otherwise
    ambiguous sources return ``None`` instead of having a pixel contract
    inferred.

    The contract name does not say how the source was compressed.  New
    consumers should call :func:`crop_run_pixel_source`, which returns the
    contract together with the compression record.
    """

    return _authoritative_contract_and_rows(crop_group, run_id=run_id)[0]


def _authoritative_contract_and_rows(
    crop_group: Any,
    *,
    run_id: str,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """The run's authoritative contract and, for the one rule that has rows, its by-row result.

    The second value is ``sampled_acquisition_crop_row_pixel_contract``'s
    result when that rule decided the run (a training crop run of the
    acquisition-hybrid provider that no earlier source profile claimed), and
    ``None`` for every other run.
    """

    strict_contract = strict_crop_required_roi_pixel_contract(
        crop_group,
        run_id=run_id,
    )
    if strict_contract is not None:
        return strict_contract, None

    source_pixels = str(
        crop_group.attrs.get("source_pixels") or crop_group.attrs.get("roi_pixel_provider") or ""
    ).strip()
    if source_pixels == SOURCE_PIXELS_HYBRID_ACQUISITION_FULL_FRAME:
        expected = orange_mono_pynvvc_luma_hybrid_pixel_contract()
        declared = normalize_pixel_contract(crop_group.attrs.get("roi_pixel_contract"))
        if declared != expected:
            raise CropRunDeclaredStateRefusal(
                "Hybrid acquisition/full-frame crop run does not declare its "
                "exact per-row pixel-source routing contract."
            )
        return expected, None
    if source_pixels != SOURCE_PIXELS_ACQUISITION_CROP_VIDEO:
        # A reviewed training crop run written by the acquisition-hybrid
        # provider (sampled_acquisition_crop_video_hybrid) is named the
        # canonical acquisition crop-video contract only when its evidence says
        # every stored row is crop-video PyNvVC luma from a source whose
        # compression is an admitted rule (lossless, or constant QP under
        # palette.orange_crop_cqp_gop1.v1; maintainer decision 2026-12-23).
        # The name describes the pixel representation; read the compression
        # beside it with crop_run_pixel_source.  A run with any full-frame
        # fallback row stays unnamed: the hybrid contract above routes rows
        # through ``source_pixel_kind_codes`` with another kind map, so it
        # does not describe that run.  Every other run returns None, as before.
        # The crop-video rows of a run with fallback rows are named by row
        # (crop_run_row_pixel_sources; maintainer decision 2026-12-24).
        by_row = sampled_acquisition_crop_row_pixel_contract(crop_group)
        return (None if by_row is None else by_row["run_contract"]), by_row
    expected = orange_mono_pynvvc_luma_pixel_contract(
        source_pixels=SOURCE_PIXELS_ACQUISITION_CROP_VIDEO,
    )
    declared = normalize_pixel_contract(crop_group.attrs.get("roi_pixel_contract"))
    if declared is not None and declared != expected:
        raise CropRunDeclaredStateRefusal(
            "Acquisition crop-video run declares a pixel contract that differs "
            "from its authoritative PyNvVC luma source profile."
        )
    return expected, None


def _contract_with_recorded_compression(
    contract: dict[str, Any] | None,
    compression: Mapping[str, Any],
) -> tuple[dict[str, Any] | None, str | None]:
    """Keep ``contract`` only beside a recorded, admitted compression.

    Returns ``(contract, None)`` or ``(None, unnamed_reason)``.  The one place
    the paired readers decide this, for a run and for its rows.
    """

    if contract is None:
        return None, "no_authoritative_pixel_contract"
    if compression["status"] != "recorded":
        return None, f"compression_{compression['status']}"
    return contract, None


def crop_run_pixel_source(
    crop_group: Any,
    *,
    run_id: str,
) -> dict[str, Any]:
    """The crop run's pixel contract and the compression of its source, together.

    ``contract`` is :func:`authoritative_crop_roi_pixel_contract`'s result, kept
    only when ``compression`` (``orange_crop_compression.crop_run_source_compression``)
    is a recorded, admitted rule; otherwise ``contract`` is ``None`` and
    ``unnamed_reason`` says why.  A consumer of this reader therefore cannot
    take a contract name without the compression beside it.  The bare
    resolver keeps its existing behaviour for existing callers.
    """

    return _crop_run_pixel_source_and_rows(crop_group, run_id=run_id)[0]


def _crop_run_pixel_source_and_rows(
    crop_group: Any,
    *,
    run_id: str,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    compression = crop_run_source_compression(crop_group)
    contract, by_row = _authoritative_contract_and_rows(crop_group, run_id=run_id)
    contract, unnamed_reason = _contract_with_recorded_compression(contract, compression)
    return {
        "contract": contract,
        "contract_name": None if contract is None else contract.get("name"),
        "compression": compression,
        "unnamed_reason": unnamed_reason,
    }, by_row


_ROW_AXIS_ARRAYS = ("roi_images", "roi_coordinates_full", "pixel_source_codes")
# ``unnamed_reason`` of a run that stores no row: nothing can be named, whatever
# the run-level reader says of the run.
UNNAMED_REASON_NO_ROWS = "no_rows"


def _note_row_axes(crop_group: Any) -> None:
    """Tell a read-noting group the shapes of the run's row-axis arrays.

    The row count decides the naming (every per-row array must have it, and a
    run whose arrays disagree is refused), and only the shapes are read, so
    nothing else would note it: an array that later gains or loses a row
    would not show to a consumer that records its reads. Each of the three
    arrays is noted by its shape when it is there and as absent when it is
    not.
    """

    if isinstance(crop_group, ReadNotingGroup):
        for name in _ROW_AXIS_ARRAYS:
            crop_group.note_shape(name)


def _stored_row_count(crop_group: Any, *, run_id: str) -> int:
    """The run's stored row count, refusing per-row arrays of different lengths.

    The rows are those of ``roi_images`` when the run stores pixels and of
    ``roi_coordinates_full`` (one crop window per row in every crop layout)
    otherwise.  ``pixel_source_codes``, when present, must have one entry per
    row.  Any of the three that is present must be an array with a row axis.
    Only shapes are read.
    """

    _note_row_axes(crop_group)
    lengths: dict[str, int] = {}
    for name in _ROW_AXIS_ARRAYS:
        if name not in crop_group:
            continue
        shape = getattr(crop_group[name], "shape", None)
        if shape is None or len(shape) < 1:
            raise CropRunDeclaredStateRefusal(
                f"Crop run {run_id!r} {name} is not an array with a row axis; "
                "its rows cannot be counted."
            )
        lengths[name] = int(shape[0])
    row_axis = [name for name in ("roi_images", "roi_coordinates_full") if name in lengths]
    if not row_axis:
        raise CropRunDeclaredStateRefusal(
            f"Crop run {run_id!r} stores neither roi_images nor roi_coordinates_full; "
            "its rows cannot be counted."
        )
    row_count = lengths[row_axis[0]]
    if any(length != row_count for length in lengths.values()):
        raise CropRunDeclaredStateRefusal(
            f"Crop run {run_id!r} per-row arrays differ in length ({lengths}); "
            "its rows cannot be named."
        )
    return row_count


def crop_run_row_pixel_sources(
    crop_group: Any,
    *,
    run_id: str,
    reads: "SourceReadView | None" = None,
) -> dict[str, Any]:
    """Which stored rows of a crop run have a named pixel format, and which do not.

    The per-row companion of :func:`crop_run_pixel_source` (maintainer decision
    2026-12-24, on "Name by row: rows from the crop video carry the shared
    name with the compression record, fallback rows stay unnamed, and seeding
    takes only the named rows": "I agree with this").  Returns:

    - ``contract`` / ``contract_name``: the pixel contract of the named rows,
      or ``None`` when no row is named;
    - ``compression``: the run's compression record, exactly as
      :func:`crop_run_pixel_source` returns it;
    - ``named_rows``: one bool per stored row, in stored row order;
    - ``row_count``, ``named_row_count``, ``unnamed_row_count``;
    - ``unnamed_row_reasons``: unnamed rows counted by reason, summing to
      ``unnamed_row_count``.  A full-frame fallback row is counted under the
      label the run's own code map gives it (``sampled_images_full_fallback``);
      a crop-video row whose own evidence contradicts its code under
      ``row_evidence_conflict``; when the whole run is unnamed for one reason,
      every row is counted under that reason.  Empty when every row is named
      and when the run stores no row;
    - ``unnamed_reason``: ``None`` when at least one row is named.  Otherwise
      ``no_rows`` for a run that stores no row,
      ``row_evidence_missing:<arrays>`` or ``row_evidence_malformed:<arrays>``
      for a run with fallback rows whose per-row evidence arrays cannot be
      read (see below), and in every other case
      :func:`crop_run_pixel_source`'s reason for the run;
    - ``evidence_unnamed_reasons``: for a training crop run of the
      acquisition-hybrid provider, the ``unnamed_reasons`` of
      ``acquisition_crop_pixel_contract_evidence``; ``None`` for other runs.

    ``contract`` and ``contract_name`` are ``None`` whenever no row is named,
    a run with no stored row included, even when
    :func:`crop_run_pixel_source` names the run.

    A run :func:`crop_run_pixel_source` names has every row named, with that
    contract.  A training crop run of the acquisition-hybrid provider that is
    unnamed only because it has full-frame fallback rows is named row by row.
    Every other condition of the run-level rule must hold for the run: the
    same evidence, an admitted and recorded compression, a known code map
    version, and no whole-run declaration.  Then a row is named
    ``orange_mono_pynvvc_luma_uint8_v1`` when its ``pixel_source_codes`` entry
    is 0 (crop video) and the row itself records what the publication
    validator requires of a crop-video row
    (``sampled_acquisition_crop_named_rows``): ``fallback_reason_codes`` 0,
    and ``source_crop_meta_row_indices``, ``source_crop_video_frame_indices``
    and ``source_crop_local_frame_ids`` all nonnegative.  A crop-video row
    that fails either is unnamed (``row_evidence_conflict``); it is never
    named and never raised on.  When one of those four arrays is absent, or is
    not its exact dtype with one entry per row, no row is named and
    ``unnamed_reason`` names the arrays.  Fallback rows carry no pixel format
    name.  Every other unnamed run has no named row; nothing is inferred.
    Whatever :func:`crop_run_pixel_source` refuses is refused here, and so is
    a run whose row-axis arrays (``roi_images``, ``roi_coordinates_full``,
    ``pixel_source_codes``) differ in length or have no row axis.

    ``reads``, when given, is told everything this reader and the readers it
    calls ask of the run, as they ask it (paths relative to the run): every
    attribute asked for by name, present or not; every array looked for and
    not there; the per-row arrays (``pixel_source_codes`` and the four
    row-evidence arrays) as stored; and the shape of ``roi_images`` and
    ``roi_coordinates_full`` (``@row_count``, ``@row_shape``), whose row
    count the naming is decided on
    (``fisheye.shared.training_export_source_digest.ReadNotingGroup``).
    Nothing is read twice, and the result is the same with or without it.
    """

    if reads is not None:
        crop_group = ReadNotingGroup(crop_group, reads)
    # Counted first, so a run whose rows cannot be counted is refused by name.
    row_count = _stored_row_count(crop_group, run_id=run_id)
    run_source, by_row = _crop_run_pixel_source_and_rows(crop_group, run_id=run_id)
    compression = run_source["compression"]
    contract = run_source["contract"]
    unnamed_reason = run_source["unnamed_reason"]
    if contract is not None:
        named_rows = np.ones(row_count, dtype=bool)
        unnamed_row_reasons: dict[str, int] = {}
    else:
        named_rows = np.zeros(row_count, dtype=bool)
        unnamed_row_reasons = {str(unnamed_reason): row_count} if row_count else {}
        # The acquisition-hybrid rule holds except for its every-row
        # condition: the crop-video rows take the name the run would have,
        # beside the same recorded compression; the other rows take none.
        # A crop-video row is named only when its own fallback reason and
        # crop-video lineage agree with its code.
        row_contract = None if by_row is None else by_row["row_contract"]
        row_contract, _ = _contract_with_recorded_compression(row_contract, compression)
        if row_contract is not None:
            crop_video_rows = np.array(by_row["crop_video_rows"], dtype=bool)
            if crop_video_rows.shape != (row_count,):  # pragma: no cover
                raise AssertionError("Crop-video rows must be one per stored row.")
            rows = sampled_acquisition_crop_named_rows(crop_group, crop_video_rows)
            if rows["refusal"] is not None:
                unnamed_reason = str(rows["refusal"])
                unnamed_row_reasons = {unnamed_reason: row_count}
            else:
                named_rows = np.array(rows["named_rows"], dtype=bool)
                unnamed_row_reasons = dict(by_row["other_row_sources"])
                if rows["conflict_row_count"]:
                    unnamed_row_reasons[ROW_EVIDENCE_CONFLICT] = int(rows["conflict_row_count"])
                if named_rows.any():
                    contract, unnamed_reason = row_contract, None
    named_row_count = int(np.count_nonzero(named_rows))
    if named_row_count == 0:
        # No named row, no contract: a run that stores no row has nothing the
        # run-level name could apply to.
        contract = None
        if unnamed_reason is None:
            unnamed_reason = UNNAMED_REASON_NO_ROWS
    if sum(unnamed_row_reasons.values()) != row_count - named_row_count:  # pragma: no cover
        raise AssertionError("Unnamed row reasons must account for every unnamed row.")
    return {
        "contract": contract,
        "contract_name": None if contract is None else contract.get("name"),
        "compression": compression,
        "named_rows": named_rows,
        "row_count": row_count,
        "named_row_count": named_row_count,
        "unnamed_row_count": row_count - named_row_count,
        "unnamed_row_reasons": unnamed_row_reasons,
        "unnamed_reason": unnamed_reason,
        "evidence_unnamed_reasons": None if by_row is None else list(by_row["unnamed_reasons"]),
    }


# Which rows a consumer of reviewed labels leaves out because of their pixels.
CROP_ROWS_EXCLUDED_FOR_UNNAMED_PIXELS_RULE = (
    "palette.crop_rows_unnamed_in_a_run_named_by_row.v1"
)


# The run attribute that says who wrote a training crop run's pixels.  Only a
# run of the acquisition-hybrid provider is ever named row by row.
CROP_RUN_PROVIDER_ATTR = "training_materialization_provider"


def crop_run_can_be_named_by_row(
    crop_group: Any,
    *,
    reads: "SourceReadView | None" = None,
) -> bool:
    """Whether :func:`crop_run_rows_excluded_for_unnamed_pixels` could exclude a row of this run.

    Rows are named one by one only in a training crop run of the
    acquisition-hybrid provider (:func:`crop_run_row_pixel_sources`); every
    other run is named as a whole or not at all, and excludes nothing.  This
    reads the one attribute that says so (``CROP_RUN_PROVIDER_ATTR``) and
    nothing else.  ``True`` does not mean a row is excluded, only that the
    run has to be asked.

    For a consumer that records what it reads of its sources (a merged
    training export): asking this first, it reads and records one attribute
    of every other crop run instead of everything the row reader consults,
    and a crop run that later becomes an acquisition-hybrid run shows as a
    change of that attribute.  It also leaves what the row reader refuses of
    such a run (per-row arrays of different lengths, an invalid manifest) to
    the consumers that need the run named: an export that excludes nothing
    is made as before.  ``reads``, when given, is told the attribute.

    It is also what decides, for a consumer of reviewed masks, what a run the
    row reader refuses means (maintainer decision 2026-12-31): a run that
    can be named by row can hold rows cut from the full frame, so its masks
    wait until it is repaired; any other refused run can have no such row
    and its masks are used as before.  Nothing but the attribute is read, so
    the question has an answer for a run whose manifest or row arrays the
    row reader refuses.
    """

    attrs = crop_group.attrs
    present = CROP_RUN_PROVIDER_ATTR in attrs
    provider = attrs.get(CROP_RUN_PROVIDER_ATTR) if present else None
    if reads is not None:
        reads.note_attribute("", CROP_RUN_PROVIDER_ATTR, present, provider)
    return provider == SAMPLED_ACQUISITION_CROP_HYBRID_MATERIALIZATION_PROVIDER


def crop_run_rows_excluded_for_unnamed_pixels(
    crop_group: Any,
    *,
    run_id: str,
    reads: "SourceReadView | None" = None,
) -> dict[str, Any]:
    """The stored rows of a crop run that label consumers leave out for their pixels.

    A row is excluded when the run names at least one of its rows
    (:func:`crop_run_row_pixel_sources`) and this row is not named: a
    full-frame fallback row, or a crop-video row whose own evidence
    contradicts its code, in a run whose other rows carry the pixel format
    name.  Labels on such a row (a mask, keypoints, a box centred on a mask)
    are not taken as training rows, whatever was written to the row later.

    A run with no named row excludes nothing.  Most crop runs made before
    pixel formats were named have no named row; their labels are used as
    before, and treating every unnamed row as excluded would empty their
    exports.  That covers a run that is unnamed as a whole for any reason,
    including one with fallback rows whose per-row evidence arrays cannot be
    read (``row_evidence_missing`` / ``row_evidence_malformed``): this
    function does not exclude its rows, and whoever needs a named run (the
    mask-seed sealer) refuses it by the reader's own reason.

    Returns ``rule`` (``CROP_ROWS_EXCLUDED_FOR_UNNAMED_PIXELS_RULE``),
    ``excluded_rows`` (one bool per stored row, in stored row order),
    ``row_count``, ``excluded_row_count`` and ``excluded_row_reasons``
    (excluded rows counted by the reader's reason, summing to
    ``excluded_row_count``; empty when no row is excluded).

    Nothing is caught: whatever :func:`crop_run_row_pixel_sources` refuses
    (a run whose rows cannot be counted, a stamped record that disagrees, a
    whole-run declaration on a mixed run) is refused here with the same
    error.  Every such refusal of the run's declared state is a
    ``CropRunDeclaredStateRefusal`` (a ``ValueError``), so a consumer that
    has to go on when a run's naming cannot be judged can catch exactly
    that; a wrong ``run_id`` stays a plain ``ValueError``.

    ``reads``, when given, is told everything the decision reads of the run
    (see :func:`crop_run_row_pixel_sources`); the result is the same with or
    without it.
    """

    sources = crop_run_row_pixel_sources(crop_group, run_id=run_id, reads=reads)
    named_rows = np.asarray(sources["named_rows"], dtype=bool)
    if int(sources["named_row_count"]) == 0:
        excluded_rows = np.zeros(int(sources["row_count"]), dtype=bool)
        excluded_row_reasons: dict[str, int] = {}
    else:
        excluded_rows = ~named_rows
        excluded_row_reasons = {
            str(reason): int(count) for reason, count in sources["unnamed_row_reasons"].items()
        }
    excluded_row_count = int(np.count_nonzero(excluded_rows))
    if sum(excluded_row_reasons.values()) != excluded_row_count:  # pragma: no cover
        raise AssertionError("Excluded row reasons must account for every excluded row.")
    return {
        "rule": CROP_ROWS_EXCLUDED_FOR_UNNAMED_PIXELS_RULE,
        "excluded_rows": excluded_rows,
        "row_count": int(sources["row_count"]),
        "excluded_row_count": excluded_row_count,
        "excluded_row_reasons": excluded_row_reasons,
    }


__all__ = [
    "CROP_RUN_REFERENCE_LEGACY_PROFILE",
    "CROP_ROWS_EXCLUDED_FOR_UNNAMED_PIXELS_RULE",
    "CROP_RUN_PROVIDER_ATTR",
    "CropRunDeclaredStateRefusal",
    "crop_run_can_be_named_by_row",
    "crop_run_pixel_source",
    "crop_run_row_pixel_sources",
    "crop_run_rows_excluded_for_unnamed_pixels",
    "UNNAMED_REASON_NO_ROWS",
    "CROP_RUN_REFERENCE_SCHEMA_ID",
    "CROP_RUN_REFERENCE_SCHEMA_VERSION",
    "CROP_RUN_REFERENCE_SIGNED_PROFILE",
    "CROP_RUN_REFERENCE_STRICT_PROFILE",
    "CROP_RUN_REFERENCE_UNVERSIONED_LEGACY_PROFILE",
    "authoritative_crop_roi_pixel_contract",
    "build_crop_run_reference",
    "strict_crop_fixed_roi_shape",
    "strict_crop_required_roi_pixel_contract",
    "strict_crop_row_source_signature_spec",
    "strict_crop_source_dimensions",
    "strict_crop_source_frame_shape",
    "validate_crop_run_reference",
]
