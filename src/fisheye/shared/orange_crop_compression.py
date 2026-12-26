"""Orange's constant-QP all-intra crop profile, and the rule that admits it.

Orange crop recordings are either lossless (``tuning`` "lossless", QP 0) or,
since Orange edc5450 (first recording 2026_11_10_14_14_34), the constant-QP
profile ``external_crop_hevc_cqp_gop1``: HEVC, tuning "hq", one constant QP
from app config ``recording.crop.external_ipc.qp`` (1..51), every frame an
IDR. Lossless crops keep their existing checks unchanged; this module decides
only whether a non-lossless crop is exactly that constant-QP profile.

The rule (``palette.orange_crop_cqp_gop1.v1``) reads the recorder summary:

- top-level ``tuning`` "hq" and ``video_metadata.encoder``: codec hevc, profile_name
  ``external_crop_hevc_cqp_gop1``, tuning "hq", rate_control_strategy cqp,
  resolved_gop_length 1, and ``qp`` equal to the rate-control QP;
- ``rate_control``: resolved_strategy cqp, const_qp_active true and an
  integer const_qp from 1 to 51. It is the authoritative rate control; the
  encoder block's bitrate and VBV fields are not read.

``requested_gop_length`` is Orange's shard routing period (25), not the
encoder GOP, and is not read. Any other combination is refused.

The same field on a lossless crop: it is 1 when crop interleaving is off and
otherwise the camera's full-frame GOP setting (25 in today's production
presets), with ``resolved_gop_length`` still 1 because every frame is a
keyframe. The lossless check therefore requires ``resolved_gop_length`` 1 and
does not require any particular routing period: ``requested_gop_length`` must
only be a positive integer, and the binding records the declared value.

The QP the recorder actually received is sealed in the start snapshot at
``session.effective_configuration.environment.ORANGE_CROP_EXTERNAL_QP``
(``{"value": "29", "source": ...}``; the value is a decimal string).
``require_start_snapshot_qp`` refuses a recording whose snapshot does not
carry it or disagrees with the summary.
"""

from __future__ import annotations

from typing import Any, Mapping

from fisheye.shared.roi_pixel_contract import CropRunDeclaredStateRefusal

CQP_GOP1_RULE_ID = "palette.orange_crop_cqp_gop1.v1"
CQP_GOP1_PROFILE = "external_crop_hevc_cqp_gop1"
CQP_TUNING = "hq"
QP_RANGE = (1, 51)
START_SNAPSHOT_QP_ENV = "ORANGE_CROP_EXTERNAL_QP"


class CropCompressionRefusal(ValueError):
    """The crop summary is not exactly an admitted crop compression profile."""


def _strict_int(value: Any) -> int | None:
    return value if type(value) is int else None


def cqp_gop1_compression(summary: Mapping[str, Any]) -> dict[str, Any]:
    """The admitted constant-QP declaration of one crop summary, or a refusal.

    Returns ``{"rule", "profile_name", "tuning", "qp"}``. Raises
    ``CropCompressionRefusal`` naming every field that does not match.
    """

    metadata = summary.get("video_metadata")
    encoder = metadata.get("encoder") if isinstance(metadata, Mapping) else None
    rate = summary.get("rate_control")
    if not isinstance(encoder, Mapping) or not isinstance(rate, Mapping):
        raise CropCompressionRefusal(
            "constant-QP crop summary lacks video_metadata.encoder or rate_control"
        )
    expected_encoder = {
        "codec": "hevc",
        "profile_name": CQP_GOP1_PROFILE,
        "tuning": CQP_TUNING,
        "rate_control_strategy": "cqp",
        "resolved_gop_length": 1,
    }
    mismatches = {
        f"encoder.{key}": encoder.get(key)
        for key, expected in expected_encoder.items()
        if encoder.get(key) != expected or type(encoder.get(key)) is not type(expected)
    }
    if summary.get("tuning") != CQP_TUNING:
        mismatches["tuning"] = summary.get("tuning")
    if rate.get("resolved_strategy") != "cqp":
        mismatches["rate_control.resolved_strategy"] = rate.get("resolved_strategy")
    if rate.get("const_qp_active") is not True:
        mismatches["rate_control.const_qp_active"] = rate.get("const_qp_active")
    qp = _strict_int(rate.get("const_qp"))
    if qp is None or not QP_RANGE[0] <= qp <= QP_RANGE[1]:
        mismatches["rate_control.const_qp"] = rate.get("const_qp")
    elif _strict_int(encoder.get("qp")) != qp:
        mismatches["encoder.qp"] = encoder.get("qp")
    if mismatches:
        raise CropCompressionRefusal(
            f"crop is neither lossless nor {CQP_GOP1_RULE_ID}: {mismatches}"
        )
    return {
        "rule": CQP_GOP1_RULE_ID,
        "profile_name": CQP_GOP1_PROFILE,
        "tuning": CQP_TUNING,
        "qp": qp,
    }


LOSSLESS_RULE_ID = "palette.orange_crop_lossless.v1"


def classify_crop_summary(summary: Mapping[str, Any]) -> dict[str, Any]:
    """Lossless or exactly constant-QP; anything else is refused.

    For training sources that previously read crops without any compression
    check. Lossless means the summary's top-level ``tuning`` is "lossless"
    and its encoder block, when present, does not say otherwise. Every other
    crop must satisfy ``palette.orange_crop_cqp_gop1.v1``.
    """

    metadata = summary.get("video_metadata")
    encoder = metadata.get("encoder") if isinstance(metadata, Mapping) else None
    encoder_tuning = encoder.get("tuning") if isinstance(encoder, Mapping) else None
    if summary.get("tuning") == "lossless":
        if encoder_tuning not in (None, "lossless"):
            raise CropCompressionRefusal(
                f"crop summary tuning 'lossless' contradicts encoder tuning {encoder_tuning!r}"
            )
        return {"rule": LOSSLESS_RULE_ID, "tuning": "lossless", "lossless": True}
    return {**cqp_gop1_compression(summary), "lossless": False}


LOSSLESS_PROFILE = "external_crop_hevc_lossless_gop1"


def recorded_crop_compression(
    encoder: Mapping[str, Any] | None,
    crop_compression: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Re-check the compression a materialized crop run recorded from its summary.

    A run records the crop encoder's fields (``encoder``) and, for a
    constant-QP source only, the ``cqp_gop1_compression`` result
    (``crop_compression``).  Returns the ``classify_crop_summary`` shape for
    that source: ``{"rule", "tuning", "lossless": True}`` for the frozen
    lossless GOP-1 encoder, or ``{"rule", "profile_name", "tuning", "qp",
    "lossless": False}`` for ``palette.orange_crop_cqp_gop1.v1``.  The summary's
    ``rate_control`` block is not recorded on a run; the recorded rule record
    and the encoder's own ``rate_control_strategy`` and ``qp`` stand for it.
    Raises ``CropCompressionRefusal`` naming every field that does not match.
    """

    if not isinstance(encoder, Mapping):
        raise CropCompressionRefusal("crop run records no encoder block")

    def mismatched(expected: Mapping[str, Any], observed: Mapping[str, Any], prefix: str) -> dict[str, Any]:
        return {
            f"{prefix}{key}": observed.get(key)
            for key, value in expected.items()
            if observed.get(key) != value or type(observed.get(key)) is not type(value)
        }

    if crop_compression is None:
        mismatches = mismatched(
            {
                "codec": "hevc",
                "profile_name": LOSSLESS_PROFILE,
                "tuning": "lossless",
                "rate_control_strategy": "lossless",
                "qp": 0,
                "resolved_gop_length": 1,
            },
            encoder,
            "encoder.",
        )
        if mismatches:
            raise CropCompressionRefusal(
                f"crop run records no constant-QP rule and is not the lossless encoder: {mismatches}"
            )
        return {"rule": LOSSLESS_RULE_ID, "tuning": "lossless", "lossless": True}
    if not isinstance(crop_compression, Mapping):
        raise CropCompressionRefusal("crop_compression must be an object when recorded")
    mismatches: dict[str, Any] = {}
    if set(crop_compression) != {"rule", "profile_name", "tuning", "qp"}:
        mismatches["crop_compression.keys"] = sorted(crop_compression)
    mismatches.update(
        mismatched(
            {"rule": CQP_GOP1_RULE_ID, "profile_name": CQP_GOP1_PROFILE, "tuning": CQP_TUNING},
            crop_compression,
            "crop_compression.",
        )
    )
    qp = _strict_int(crop_compression.get("qp"))
    if qp is None or not QP_RANGE[0] <= qp <= QP_RANGE[1]:
        mismatches["crop_compression.qp"] = crop_compression.get("qp")
    mismatches.update(
        mismatched(
            {
                "codec": "hevc",
                "profile_name": CQP_GOP1_PROFILE,
                "tuning": CQP_TUNING,
                "rate_control_strategy": "cqp",
                "resolved_gop_length": 1,
            },
            encoder,
            "encoder.",
        )
    )
    if qp is not None and _strict_int(encoder.get("qp")) != qp:
        mismatches["encoder.qp"] = encoder.get("qp")
    if mismatches:
        raise CropCompressionRefusal(
            f"crop run compression is neither lossless nor {CQP_GOP1_RULE_ID}: {mismatches}"
        )
    return {
        "rule": CQP_GOP1_RULE_ID,
        "profile_name": CQP_GOP1_PROFILE,
        "tuning": CQP_TUNING,
        "qp": qp,
        "lossless": False,
    }


CROP_SOURCE_COMPRESSION_ATTR = "source_crop_compression"
CROP_SOURCE_COMPRESSION_READ_SCHEMA_ID = "palette.crop_run_source_compression"
CROP_SOURCE_COMPRESSION_READ_SCHEMA_VERSION = 1
COMPRESSION_KIND_LOSSLESS = "lossless"
COMPRESSION_KIND_CONSTANT_QP = "constant_qp"
COMPRESSION_KIND_UNKNOWN = "unknown"
_RECORD_SUMMARY_FIELDS = ("summary_path", "summary_sha256")


def _admitted_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """The rule fields of a ``source_crop_compression`` record, re-checked."""

    rule = record.get("rule")
    core = {key: value for key, value in record.items() if key not in _RECORD_SUMMARY_FIELDS}
    if rule == LOSSLESS_RULE_ID:
        if core != {"rule": LOSSLESS_RULE_ID, "tuning": "lossless", "lossless": True}:
            raise CropCompressionRefusal(f"source_crop_compression is not the lossless record: {core}")
        return core
    if rule == CQP_GOP1_RULE_ID:
        qp = _strict_int(core.get("qp"))
        expected = {
            "rule": CQP_GOP1_RULE_ID,
            "profile_name": CQP_GOP1_PROFILE,
            "tuning": CQP_TUNING,
            "qp": qp,
            "lossless": False,
        }
        if qp is None or not QP_RANGE[0] <= qp <= QP_RANGE[1] or core != expected:
            raise CropCompressionRefusal(
                f"source_crop_compression is not a {CQP_GOP1_RULE_ID} record: {core}"
            )
        return core
    raise CropCompressionRefusal(f"source_crop_compression names no admitted rule: {rule!r}")


def crop_run_source_compression(crop_group: Any) -> dict[str, Any]:
    """The compression of the crop video a crop run's pixels came from.

    The one reader every consumer uses.  It reads only what the run records:

    - ``source_crop_compression`` (the ``classify_crop_summary`` result plus
      the summary path and SHA-256), written by the acquisition crop-video
      training exports and, since 2026-12-23, by the sampled acquisition-hybrid
      training writer;
    - for an acquisition-hybrid training run, ``acquisition_encoder_contract``
      (its encoder fields and, for constant QP, ``crop_compression``), which
      every run of that writer carries, older ones included.

    When both are present they must agree.  Returns ``status`` ``recorded``
    with ``kind`` ``lossless`` or ``constant_qp``, the admitted ``rule`` and
    the recorded ``codec``, ``profile_name``, ``tuning``, ``qp`` and
    ``resolved_gop_length`` (``None`` where the run does not record a field);
    ``status`` ``not_recorded`` with ``kind`` ``unknown`` when the run records
    no compression; or ``status`` ``not_admitted`` with the refusal when what it
    records is not an admitted rule.  Nothing is inferred from file names,
    videos or defaults.
    """

    attrs = crop_group.attrs
    recorded_by: list[str] = []
    record_core: dict[str, Any] | None = None
    encoder: Mapping[str, Any] | None = None
    summary: dict[str, Any] = {}
    refusal: str | None = None
    raw_record = attrs.get(CROP_SOURCE_COMPRESSION_ATTR)
    if raw_record is not None:
        recorded_by.append(CROP_SOURCE_COMPRESSION_ATTR)
        if not isinstance(raw_record, Mapping):
            refusal = "source_crop_compression is not an object"
        else:
            summary = {key: raw_record.get(key) for key in _RECORD_SUMMARY_FIELDS if key in raw_record}
            try:
                record_core = _admitted_record(raw_record)
            except CropCompressionRefusal as exc:
                refusal = str(exc)
    encoder_contract = attrs.get("acquisition_encoder_contract")
    binding_core: dict[str, Any] | None = None
    if isinstance(encoder_contract, Mapping):
        recorded_by.append("acquisition_encoder_contract")
        candidate = encoder_contract.get("encoder")
        encoder = candidate if isinstance(candidate, Mapping) else None
        if refusal is None:
            try:
                binding_core = recorded_crop_compression(
                    encoder, encoder_contract.get("crop_compression")
                )
            except CropCompressionRefusal as exc:
                refusal = str(exc)
    if refusal is None and record_core is not None and binding_core is not None:
        if record_core != binding_core:
            raise CropRunDeclaredStateRefusal(
                "source_crop_compression disagrees with acquisition_encoder_contract: "
                f"{record_core} != {binding_core}"
            )
    core = record_core if record_core is not None else binding_core
    result: dict[str, Any] = {
        "schema_id": CROP_SOURCE_COMPRESSION_READ_SCHEMA_ID,
        "schema_version": CROP_SOURCE_COMPRESSION_READ_SCHEMA_VERSION,
        "recorded_by": recorded_by,
        "status": "recorded",
        "kind": COMPRESSION_KIND_UNKNOWN,
        "rule": None,
        "codec": None,
        "profile_name": None,
        "tuning": None,
        "qp": None,
        "resolved_gop_length": None,
        "refusal": None,
        **summary,
    }
    if refusal is not None:
        result.update({"status": "not_admitted", "refusal": refusal})
        return result
    if core is None:
        result["status"] = "not_recorded"
        return result
    result.update(
        {
            "kind": COMPRESSION_KIND_LOSSLESS if core["lossless"] else COMPRESSION_KIND_CONSTANT_QP,
            "rule": core["rule"],
            "tuning": core.get("tuning"),
            "profile_name": core.get("profile_name"),
            "qp": core.get("qp"),
        }
    )
    if encoder is not None:
        for key in ("codec", "profile_name", "qp", "resolved_gop_length"):
            value = encoder.get(key)
            if value is not None:
                result[key] = value
    return result


def start_snapshot_crop_qp(snapshot: Mapping[str, Any]) -> int:
    """The crop QP Orange's recorder received, from the sealed start snapshot."""

    session = snapshot.get("session")
    effective = session.get("effective_configuration") if isinstance(session, Mapping) else None
    environment = effective.get("environment") if isinstance(effective, Mapping) else None
    entry = environment.get(START_SNAPSHOT_QP_ENV) if isinstance(environment, Mapping) else None
    value = entry.get("value") if isinstance(entry, Mapping) else None
    if not isinstance(value, str) or not value.isascii() or not value.isdecimal():
        raise CropCompressionRefusal(
            "start snapshot session.effective_configuration.environment."
            f"{START_SNAPSHOT_QP_ENV}.value is not a decimal string: {value!r}"
        )
    return int(value)


def require_start_snapshot_qp(snapshot: Mapping[str, Any], qp: int) -> None:
    sealed = start_snapshot_crop_qp(snapshot)
    if sealed != qp:
        raise CropCompressionRefusal(
            f"crop summary QP {qp} disagrees with the start snapshot's "
            f"{START_SNAPSHOT_QP_ENV} {sealed}"
        )


__all__ = [
    "COMPRESSION_KIND_CONSTANT_QP",
    "COMPRESSION_KIND_LOSSLESS",
    "COMPRESSION_KIND_UNKNOWN",
    "CROP_SOURCE_COMPRESSION_ATTR",
    "CROP_SOURCE_COMPRESSION_READ_SCHEMA_ID",
    "CROP_SOURCE_COMPRESSION_READ_SCHEMA_VERSION",
    "LOSSLESS_PROFILE",
    "crop_run_source_compression",
    "recorded_crop_compression",
    "CQP_GOP1_PROFILE",
    "CQP_GOP1_RULE_ID",
    "CropCompressionRefusal",
    "LOSSLESS_RULE_ID",
    "classify_crop_summary",
    "cqp_gop1_compression",
    "require_start_snapshot_qp",
    "start_snapshot_crop_qp",
]
