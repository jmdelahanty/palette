"""Validated Citrus protocol semantic identity and ordered-step recipe.

The recording filename and Palette stimulus-run name are recording/run
locators.  They are not protocol identities.  Modern Citrus recordings carry
a protocol-snapshot contract that provides that identity:

``protocol_semantic_hash``
    SHA-256 of the exact UTF-8 bytes in ``protocol_semantic_json``.
``protocol_semantic_json``
    Calibration-independent semantic protocol identity.
``protocol_trial_index_json``
    Ordered, analysis-facing step and trial metadata bound to the semantic
    hash.
``protocol_trial_index_hash``
    Present and required for Citrus snapshot v2.  It authenticates the exact
    UTF-8 bytes in ``protocol_trial_index_json``.  Citrus v1 does not provide
    this dataset, so Palette computes and explicitly labels a local digest for
    that compatibility contract.

This module validates those three values as one indivisible contract.  It does
not derive a replacement semantic hash from ``protocol_definition_json`` and
does not infer a display context from a recording or step name.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
import re
from types import MappingProxyType
from typing import Any, Mapping

import h5py
import numpy as np

from fisheye.shared.citrus_enums import STIMULUS_MODE
from fisheye.shared.heading_convention import (
    LEGACY_CANVAS_ANGLE,
    STIMULUS_ANGLE_CONVENTION,
)


PROTOCOL_SEMANTIC_HASH_H5_PATH = "/protocol_snapshot/protocol_semantic_hash"
PROTOCOL_SEMANTIC_JSON_H5_PATH = "/protocol_snapshot/protocol_semantic_json"
PROTOCOL_TRIAL_INDEX_JSON_H5_PATH = (
    "/protocol_snapshot/protocol_trial_index_json"
)
PROTOCOL_TRIAL_INDEX_HASH_H5_PATH = (
    "/protocol_snapshot/protocol_trial_index_hash"
)

PROTOCOL_SEMANTIC_SCHEMA_ID = "citrus.protocol.semantic"
PROTOCOL_SEMANTIC_SCHEMA_VERSION = 1
PROTOCOL_SEMANTIC_NORMALIZATION_POLICY = "citrus.protocol.semantic.v1"
PROTOCOL_TRIAL_INDEX_SCHEMA_ID = "citrus.protocol.trial_index"
PROTOCOL_TRIAL_INDEX_SCHEMA_VERSIONS = frozenset({1, 2})
PROTOCOL_TRIAL_INDEX_NORMALIZATION_POLICIES = MappingProxyType(
    {
        1: "citrus.protocol.trial_index.v1",
        2: "citrus.protocol.trial_index.v2",
    }
)

# Stimulus angle convention v1 (agent-contracts citrus-palette/angles, unified
# H5 admission revision 5 / catalog angle_v1): the protocol carries a top-level
# ``stimulus_angle_convention`` under semantic policy v2 and trial index v3.
# Accepted only when the caller passes the convention its admitted binding
# fixed; the default (legacy) keeps the historical v1/v2 contract unchanged.
PROTOCOL_SEMANTIC_ANGLE_V1_NORMALIZATION_POLICY = "citrus.protocol.semantic.v2"
# Semantic recipe v3 (agent-contracts citrus-palette/angles pairing revision 2,
# semantic_policy_pairing_v2.json; Citrus #86, recipe 2e870c8): admitted
# alongside v2 under the same angle_v1 binding and trial index v3. v3 also
# hashes, on every chaser step, ``z_eff`` (null when the authored value is 0),
# ``target_radius``, chase-phase ``target_reference`` and ``loom`` whenever a
# chaser has an ``appearance_drive``. Every protocol hash differs between v2
# and v3; pool across them only through ``semantic_v2_relabels_to_v3``.
PROTOCOL_SEMANTIC_RECIPE_V3_NORMALIZATION_POLICY = "citrus.protocol.semantic.v3"
# Semantic recipe v4 (pairing revision 3, semantic_policy_pairing_v3.json;
# Citrus #102): v3 plus one session-level ``identity.stimulus_render_rate_hz``,
# a positive JSON integer present on every v4 identity (120 included), because
# the chaser draws per update tick and one hash must never name a 120 Hz and a
# 240 Hz stimulus. Every v1-v3 recording ran at 120 Hz. Trial index stays v3.
# Pool v3 into v4 only through ``semantic_v3_relabels_to_v4``.
PROTOCOL_SEMANTIC_RECIPE_V4_NORMALIZATION_POLICY = "citrus.protocol.semantic.v4"
STIMULUS_RENDER_RATE_KEY = "stimulus_render_rate_hz"
ADMITTED_STIMULUS_RENDER_RATES_HZ = frozenset({120, 240})
PRE_V4_STIMULUS_RENDER_RATE_HZ = 120
# Semantic recipe v5 (pairing revision 4, semantic_policy_pairing_v4.json;
# Citrus #114, be2cd47): v4 with, on every chaser step, ``z_eff`` removed and
# ``z_eff_source = "arena_media_stack"`` hashed, because Citrus now computes
# z_eff per arena at START from the rig's measured media stack. v5 is the only
# policy paired with trial index v4 (target ``z_eff_mm`` -> ``z_eff_source``).
# There is no v4-to-v5 relabel: the rendered stimulus differs. The per-arena
# value is a recording fact in /geometry/calibration/z_eff.
PROTOCOL_SEMANTIC_RECIPE_V5_NORMALIZATION_POLICY = "citrus.protocol.semantic.v5"
Z_EFF_SOURCE_ARENA_MEDIA_STACK = "arena_media_stack"
# Semantic recipe v6 (pairing revision 5, semantic_policy_pairing_v5.json;
# Citrus #127): v5 with every chaser of every chaser step carrying a hashed
# ``role``, "test" or "sham" (a sham is drawn in the background's displayed
# code and never moves). v6 is the only policy paired with trial index v5,
# whose chasers carry the same role. Render rate, ``z_eff_source`` and the
# per-arena z_eff group are unchanged from v5. Pool v5 into v6 only through
# ``semantic_v5_crosswalks_to_v6``.
PROTOCOL_SEMANTIC_RECIPE_V6_NORMALIZATION_POLICY = "citrus.protocol.semantic.v6"
# Semantic recipe v7 (pairing revision 6, semantic_policy_pairing_v6.json,
# agent-contracts 9543e5f7; Citrus moving sham): v6's identity fields under a
# new label, because a v7 sham may move and v7 draws shams after test chasers.
# Paired with trial index v5, like v6, so every role rule is selected by the
# identity's normalization_policy. The intake recheck drops S3 (sham passive)
# and T1 (test differs from background) and adds N16 (at most 16 chasers per
# step). Only unified admission revision 8 (sham_ring_v1) admits a v7 file;
# that pairing is checked by the unified H5 reader, not here.
PROTOCOL_SEMANTIC_RECIPE_V7_NORMALIZATION_POLICY = "citrus.protocol.semantic.v7"
# The recipes whose chaser steps carry a hashed role.
PROTOCOL_SEMANTIC_CHASER_ROLE_POLICIES = frozenset(
    {
        PROTOCOL_SEMANTIC_RECIPE_V6_NORMALIZATION_POLICY,
        PROTOCOL_SEMANTIC_RECIPE_V7_NORMALIZATION_POLICY,
    }
)
# Citrus renders at most 16 chasers per step (MAX_CHASERS, ChaserStimulus.h);
# from v7 it refuses more at load.
MAX_RENDERED_CHASERS = 16
CHASER_ROLES = ("test", "sham")
CHASER_ROLE_ABSENT_HASHES_AS = "test"
PASSIVE_BEHAVIOR_MODE_ID = 1
# The recipes whose chaser steps hash z_eff_source and carry the z_eff group.
PROTOCOL_SEMANTIC_Z_EFF_SOURCE_POLICIES = frozenset(
    {
        PROTOCOL_SEMANTIC_RECIPE_V5_NORMALIZATION_POLICY,
        PROTOCOL_SEMANTIC_RECIPE_V6_NORMALIZATION_POLICY,
        PROTOCOL_SEMANTIC_RECIPE_V7_NORMALIZATION_POLICY,
    }
)
PROTOCOL_SEMANTIC_ANGLE_V1_NORMALIZATION_POLICIES = (
    PROTOCOL_SEMANTIC_ANGLE_V1_NORMALIZATION_POLICY,
    PROTOCOL_SEMANTIC_RECIPE_V3_NORMALIZATION_POLICY,
    PROTOCOL_SEMANTIC_RECIPE_V4_NORMALIZATION_POLICY,
    PROTOCOL_SEMANTIC_RECIPE_V5_NORMALIZATION_POLICY,
    PROTOCOL_SEMANTIC_RECIPE_V6_NORMALIZATION_POLICY,
    PROTOCOL_SEMANTIC_RECIPE_V7_NORMALIZATION_POLICY,
)
CHASER_STIMULUS_MODE_ID = 12
PROTOCOL_TRIAL_INDEX_ANGLE_V1_SCHEMA_VERSION = 3
PROTOCOL_TRIAL_INDEX_ANGLE_V1_NORMALIZATION_POLICY = "citrus.protocol.trial_index.v3"
PROTOCOL_TRIAL_INDEX_RECIPE_V5_SCHEMA_VERSION = 4
PROTOCOL_TRIAL_INDEX_RECIPE_V5_NORMALIZATION_POLICY = "citrus.protocol.trial_index.v4"
PROTOCOL_TRIAL_INDEX_RECIPE_V6_SCHEMA_VERSION = 5
PROTOCOL_TRIAL_INDEX_RECIPE_V6_NORMALIZATION_POLICY = "citrus.protocol.trial_index.v5"
# Trial index v5 (Citrus src/schemas/protocol_trial_index_v5.schema.json,
# vendored from agent-contracts; the pairing names its sha256).
PROTOCOL_TRIAL_INDEX_V5_SCHEMA = (
    "citrus_protocol_trial_index_v5.schema.json",
    "f5f3047d746884ec09e26d414278305f20d1d5b56f2f91630a1e9fb39521c85c",
)
# Trial index versions whose chaser target names z_eff_source (v4 and v5).
PROTOCOL_TRIAL_INDEX_Z_EFF_SOURCE_SCHEMA_VERSIONS = frozenset(
    {
        PROTOCOL_TRIAL_INDEX_RECIPE_V5_SCHEMA_VERSION,
        PROTOCOL_TRIAL_INDEX_RECIPE_V6_SCHEMA_VERSION,
    }
)
# Under angle_v1 the semantic policy fixes the trial index version; any other
# pairing is corruption.
PROTOCOL_TRIAL_INDEX_BY_ANGLE_V1_POLICY = MappingProxyType(
    {
        PROTOCOL_SEMANTIC_ANGLE_V1_NORMALIZATION_POLICY: (
            PROTOCOL_TRIAL_INDEX_ANGLE_V1_SCHEMA_VERSION,
            PROTOCOL_TRIAL_INDEX_ANGLE_V1_NORMALIZATION_POLICY,
        ),
        PROTOCOL_SEMANTIC_RECIPE_V3_NORMALIZATION_POLICY: (
            PROTOCOL_TRIAL_INDEX_ANGLE_V1_SCHEMA_VERSION,
            PROTOCOL_TRIAL_INDEX_ANGLE_V1_NORMALIZATION_POLICY,
        ),
        PROTOCOL_SEMANTIC_RECIPE_V4_NORMALIZATION_POLICY: (
            PROTOCOL_TRIAL_INDEX_ANGLE_V1_SCHEMA_VERSION,
            PROTOCOL_TRIAL_INDEX_ANGLE_V1_NORMALIZATION_POLICY,
        ),
        PROTOCOL_SEMANTIC_RECIPE_V5_NORMALIZATION_POLICY: (
            PROTOCOL_TRIAL_INDEX_RECIPE_V5_SCHEMA_VERSION,
            PROTOCOL_TRIAL_INDEX_RECIPE_V5_NORMALIZATION_POLICY,
        ),
        PROTOCOL_SEMANTIC_RECIPE_V6_NORMALIZATION_POLICY: (
            PROTOCOL_TRIAL_INDEX_RECIPE_V6_SCHEMA_VERSION,
            PROTOCOL_TRIAL_INDEX_RECIPE_V6_NORMALIZATION_POLICY,
        ),
        PROTOCOL_SEMANTIC_RECIPE_V7_NORMALIZATION_POLICY: (
            PROTOCOL_TRIAL_INDEX_RECIPE_V6_SCHEMA_VERSION,
            PROTOCOL_TRIAL_INDEX_RECIPE_V6_NORMALIZATION_POLICY,
        ),
    }
)

# Reactive phototaxis v1 (agent-contracts #98 revision 5): a PHOTOTAXIS step
# whose two-tone split follows the fish's midline declares
# ``features.fill.type == "heading_split"`` with ``features.fill.style`` and a
# ``features.reactive`` block, each present exactly when that fill type is.
# Only unified admission revision 6 admits such a step; every earlier
# revision refuses it. ``gradient`` is reserved: revision 6 refuses it too.
HEADING_SPLIT_FILL_TYPE = "heading_split"
HEADING_SPLIT_STIMULUS_MODE_ID = 18
HEADING_SPLIT_ADMITTED_FILL_STYLES = frozenset({"two_tone"})
HEADING_SPLIT_RESERVED_FILL_STYLES = frozenset({"gradient"})
HEADING_SPLIT_REACTIVE_CONSTANTS = MappingProxyType(
    {
        "module": "PhototaxisHeadingSplit",
        "heading_definition_ref": (
            "agent-contracts:citrus-palette/heading/heading_convention_v1.json"
        ),
        "camera_view_assumed": "dorsal_unmirrored",
        "side_rule_id": "projected_left_axis_v1",
        "hysteresis_frame": "camera",
    }
)
HEADING_SPLIT_REACTIVE_KEYS = frozenset(HEADING_SPLIT_REACTIVE_CONSTANTS) | frozenset(
    {
        "fill_style",
        "minimum_keypoint_confidence",
        "minimum_heading_displacement_degrees",
        "maximum_held_heading_updates",
        "unknown_heading_fallback",
        "left_side",
    }
)
HEADING_SPLIT_FALLBACKS = frozenset({"static_fill", "uniform_side_a", "uniform_side_b"})
HEADING_SPLIT_LEFT_SIDES = frozenset({"side_a", "side_b"})
HEADING_SPLIT_FILL_CONSTANTS = MappingProxyType(
    {"domain": "experimental_area", "outside_area_policy": "side_b_v1"}
)
# The semantic identity's phototaxis parameters (Citrus protocol_semantic_hash
# Phototaxis(), c0c0607): fill_type_id 2 with a nested heading_split object of
# enum ids and scaled numbers, mirrored by name in the trial index.
HEADING_SPLIT_SEMANTIC_FILL_TYPE_ID = 2
HEADING_SPLIT_SEMANTIC_IDS = MappingProxyType(
    {
        "fill_style": ("fill_style_id", ("two_tone", "gradient")),
        "left_side": ("left_side_id", ("side_a", "side_b")),
        "unknown_heading_fallback": (
            "unknown_heading_fallback_id",
            ("static_fill", "uniform_side_a", "uniform_side_b"),
        ),
    }
)
HEADING_SPLIT_SEMANTIC_SCALED = MappingProxyType(
    {
        "minimum_keypoint_confidence": "fraction",
        "minimum_heading_displacement_degrees": "scalar",
    }
)
HEADING_SPLIT_SEMANTIC_KEYS = frozenset(
    [field for field, _names in HEADING_SPLIT_SEMANTIC_IDS.values()]
    + list(HEADING_SPLIT_SEMANTIC_SCALED)
    + ["maximum_held_heading_updates", "module"]
)

PROTOCOL_SNAPSHOT_SCHEMA_ID = "citrus.protocol.snapshot"
PROTOCOL_SNAPSHOT_SCHEMA_VERSION = 2
PROTOCOL_SNAPSHOT_POLICY_ID = "citrus.protocol.snapshot.v2"
PROTOCOL_SNAPSHOT_VALID_STATUS = "valid"

TRIAL_INDEX_INTEGRITY_LOCAL = "palette_computed_not_producer_asserted"
TRIAL_INDEX_INTEGRITY_PRODUCER = "producer_asserted_exact_bytes"

PALETTE_PROTOCOL_SNAPSHOT_SCHEMA_ID = "palette.stimulus.protocol_snapshot.v1"
PALETTE_PROTOCOL_SNAPSHOT_SCHEMA_VERSION = 1
PALETTE_PROTOCOL_RECIPE_SCHEMA_ID = "palette.stimulus.protocol_recipe.v1"
PALETTE_PROTOCOL_RECIPE_SCHEMA_VERSION = 1

_SHA256_RE = re.compile(r"^sha256:([0-9a-f]{64})$")


class ProtocolSemanticContractError(ValueError):
    """Raised when a producer semantic protocol contract is incomplete or stale."""


def _decode_scalar_text(value: Any, *, name: str) -> str:
    if isinstance(value, bytes):
        text = value.decode("utf-8")
    elif isinstance(value, str):
        text = value
    elif hasattr(value, "item"):
        return _decode_scalar_text(value.item(), name=name)
    else:
        raise ProtocolSemanticContractError(f"{name} is not UTF-8 scalar text.")
    if not text:
        raise ProtocolSemanticContractError(f"{name} is empty.")
    return text


def _parse_object(text: str, *, name: str) -> Mapping[str, Any]:
    def reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ProtocolSemanticContractError(
                    f"{name} contains duplicate JSON key {key!r}."
                )
            result[key] = value
        return result

    try:
        value = json.loads(text, object_pairs_hook=reject_duplicate_keys)
    except json.JSONDecodeError as exc:
        raise ProtocolSemanticContractError(f"{name} is not valid JSON.") from exc
    if not isinstance(value, Mapping):
        raise ProtocolSemanticContractError(f"{name} must contain one JSON object.")
    return value


def _require_exact(value: object, expected: object, *, name: str) -> None:
    if type(value) is not type(expected) or value != expected:
        raise ProtocolSemanticContractError(
            f"{name} must be {expected!r}, got {value!r}."
        )


def _require_int(value: object, *, name: str, minimum: int | None = None) -> int:
    if type(value) is not int:
        raise ProtocolSemanticContractError(f"{name} must be one exact integer.")
    result = int(value)
    if minimum is not None and result < minimum:
        raise ProtocolSemanticContractError(
            f"{name} must be greater than or equal to {minimum}."
        )
    return result


def _require_number(value: object, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProtocolSemanticContractError(f"{name} must be one JSON number.")
    result = float(value)
    if not math.isfinite(result):
        raise ProtocolSemanticContractError(f"{name} must be finite.")
    return result


def _scaled_number(value: object, *, name: str) -> float:
    """Decode Citrus v1 scaled numbers without accepting booleans.

    Citrus deliberately serializes decimal scales such as ``"1e-3"`` as
    strings while serializing the scaled integer value as a JSON number.
    """

    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise ProtocolSemanticContractError(
            f"{name} must be one finite scaled-number component."
        )
    if isinstance(value, str) and (not value or value != value.strip()):
        raise ProtocolSemanticContractError(
            f"{name} must be one canonical nonempty decimal string."
        )
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ProtocolSemanticContractError(f"{name} must be finite.") from exc
    if not math.isfinite(result):
        raise ProtocolSemanticContractError(f"{name} must be finite.")
    return result


def _duration_seconds(value: object, *, name: str) -> float:
    if not isinstance(value, Mapping):
        raise ProtocolSemanticContractError(f"{name} must be a scaled duration object.")
    _require_exact(value.get("unit"), "s", name=f"{name}.unit")
    scale = _scaled_number(value.get("scale"), name=f"{name}.scale")
    raw = _scaled_number(value.get("value"), name=f"{name}.value")
    seconds = scale * raw
    if not math.isfinite(seconds) or seconds < 0:
        raise ProtocolSemanticContractError(
            f"{name} must resolve to a finite non-negative duration."
        )
    return seconds


def _optional_rgba8(features: Mapping[str, Any]) -> tuple[int, int, int, int] | None:
    color = features.get("resolved_color")
    if color is None:
        return None
    if not isinstance(color, Mapping):
        raise ProtocolSemanticContractError(
            "protocol trial-index resolved_color must be one object."
        )
    _require_exact(
        color.get("color_space"),
        "srgb",
        name="protocol trial-index resolved_color.color_space",
    )
    rgba = color.get("rgba8")
    if not isinstance(rgba, list) or len(rgba) != 4:
        raise ProtocolSemanticContractError(
            "protocol trial-index resolved_color.rgba8 must contain four uint8 values."
        )
    if any(type(value) is not int or not 0 <= value <= 255 for value in rgba):
        raise ProtocolSemanticContractError(
            "protocol trial-index resolved_color.rgba8 must contain four uint8 values."
        )
    return tuple(rgba)  # type: ignore[return-value]


# SOLID_COLOR (mode 22, agent-contracts stimulus vocabulary): a uniform
# authored colour, opaque, with no brightness. The trial index always records
# the displayed code and names it only by CitrusColor::SolidColorName. Never
# "solid_black": the standalone SOLID_BLACK baseline stays mode 4 only.
SOLID_COLOR_STIMULUS_MODE_ID = 22
SOLID_COLOR_CUSTOM_COLOR_TYPE_ID = 2
SOLID_COLOR_BACKGROUND_ELEMENT = MappingProxyType(
    {
        "brightness": 1,
        "derivation": "plain_v1",
        "quantization": "rgba8_round_half_up_v1",
        "contrast_profile_digest": None,
    }
)


def _json_equal(value: object) -> object:
    """Plain JSON value for exact comparison; bool never equals an integer."""

    if isinstance(value, Mapping):
        return {str(key): _json_equal(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_equal(item) for item in value]
    if isinstance(value, bool):
        return ("bool", value)
    return value


def _solid_color_name(rgba8: tuple[int, int, int, int]) -> str | None:
    if rgba8 == (0, 0, 0, 255):
        return "black"
    if rgba8 == (255, 255, 255, 255):
        return "white"
    red, green, blue, alpha = rgba8
    if red == green == blue and alpha == 255:
        return "gray"
    return None


def _validate_solid_color_features(
    features: Mapping[str, Any], *, parameters: object, step_index: int
) -> None:
    name = f"trial step {step_index} SOLID_COLOR"
    rgba8 = _optional_rgba8(features)
    if rgba8 is None:
        raise ProtocolSemanticContractError(f"{name} requires features.resolved_color.")
    # The semantic identity carries the authored colour's recorded form; with
    # no brightness it is exactly the displayed code.
    expected_parameters = {
        "color": {"color_space": "srgb", "rgba8": list(rgba8)},
        "color_type_id": SOLID_COLOR_CUSTOM_COLOR_TYPE_ID,
        "type": "ProtocolSolidColorParams",
    }
    if not isinstance(parameters, Mapping) or _json_equal(parameters) != expected_parameters:
        raise ProtocolSemanticContractError(
            f"semantic step {step_index} SOLID_COLOR parameters must be exactly "
            f"{expected_parameters!r}."
        )
    if rgba8[3] != 255:
        raise ProtocolSemanticContractError(
            f"{name} resolved_color must be opaque (alpha 255), got {list(rgba8)}."
        )
    _require_exact(
        features.get("color_name"),
        _solid_color_name(rgba8),
        name=f"{name} features.color_name for rgba8 {list(rgba8)}",
    )
    appearance = features.get("appearance")
    if appearance is None:
        return
    elements = appearance.get("elements") if isinstance(appearance, Mapping) else None
    background = elements.get("background") if isinstance(elements, Mapping) else None
    if not isinstance(background, Mapping) or _optional_rgba8(background) != rgba8:
        raise ProtocolSemanticContractError(
            f"{name} features.appearance.elements.background.resolved_color "
            "must equal features.resolved_color."
        )
    for key, expected in SOLID_COLOR_BACKGROUND_ELEMENT.items():
        if key not in background or background[key] != expected or type(background[key]) is bool:
            raise ProtocolSemanticContractError(
                f"{name} features.appearance.elements.background.{key} must be {expected!r}."
            )


def _display_context(
    *,
    stimulus_family: str,
    stimulus_mode: str,
    features: Mapping[str, Any],
) -> str:
    rgba8 = _optional_rgba8(features)
    color_name_raw = features.get("color_name")
    if color_name_raw is None:
        color_name = None
    elif (
        type(color_name_raw) is not str
        or not color_name_raw
        or color_name_raw != color_name_raw.strip()
        or color_name_raw != color_name_raw.lower()
    ):
        raise ProtocolSemanticContractError(
            "protocol trial-index color_name must be one canonical lowercase string."
        )
    else:
        color_name = color_name_raw
    if color_name == "black" and rgba8 is not None and rgba8 != (0, 0, 0, 255):
        raise ProtocolSemanticContractError(
            "protocol trial-index black name contradicts resolved_color.rgba8."
        )
    if color_name not in (None, "black") and rgba8 == (0, 0, 0, 255):
        raise ProtocolSemanticContractError(
            "protocol trial-index resolved black contradicts color_name."
        )
    if (
        stimulus_family == "solid_color"
        and stimulus_mode == "SOLID_BLACK"
        and rgba8 == (0, 0, 0, 255)
        and color_name in (None, "black")
    ):
        return "solid_black"
    if stimulus_family == "chaser" or stimulus_mode == "CHASER":
        return "chaser"
    return "other"


def _freeze_json(value: object) -> object:
    if isinstance(value, Mapping):
        return MappingProxyType(
            {str(key): _freeze_json(item) for key, item in value.items()}
        )
    if isinstance(value, list):
        return tuple(_freeze_json(item) for item in value)
    return value


@dataclass(frozen=True)
class ProtocolStepIdentity:
    """One producer-authored step in exact recipe order."""

    step_index: int
    stimulus_mode_id: int
    stimulus_mode: str
    stimulus_family: str
    duration_s: float
    index_status: str
    display_context: str
    resolved_color_rgba8: tuple[int, int, int, int] | None

    def to_record(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "stimulus_mode_id": self.stimulus_mode_id,
            "stimulus_mode": self.stimulus_mode,
            "stimulus_family": self.stimulus_family,
            "duration_s": self.duration_s,
            "index_status": self.index_status,
            "display_context": self.display_context,
            "resolved_color_rgba8": (
                list(self.resolved_color_rgba8)
                if self.resolved_color_rgba8 is not None
                else None
            ),
        }


@dataclass(frozen=True)
class ProtocolSemanticSnapshot:
    """Verified producer semantic identity plus ordered analysis recipe."""

    semantic_hash: str
    semantic_json: str
    trial_index_json: str
    trial_index_sha256: str
    trial_index_schema_version: int
    trial_index_integrity_status: str
    snapshot_schema_version: int
    snapshot_policy_id: str
    steps: tuple[ProtocolStepIdentity, ...]
    semantic_payload: Mapping[str, Any]
    trial_index_payload: Mapping[str, Any]

    @property
    def stimulus_render_rate_hz(self) -> int | None:
        """The v4 identity's render rate; None before v4 (those ran at 120 Hz)."""

        identity = self.semantic_payload.get("identity")
        if not isinstance(identity, Mapping):
            return None
        rate = identity.get(STIMULUS_RENDER_RATE_KEY)
        return rate if type(rate) is int else None

    @property
    def mode_sequence(self) -> tuple[str, ...]:
        return tuple(step.stimulus_mode for step in self.steps)

    @property
    def recipe_label(self) -> str:
        return " -> ".join(self.mode_sequence)

    @property
    def step_count(self) -> int:
        return len(self.steps)

    def recipe_record(self) -> dict[str, Any]:
        return {
            "schema_id": PALETTE_PROTOCOL_RECIPE_SCHEMA_ID,
            "schema_version": PALETTE_PROTOCOL_RECIPE_SCHEMA_VERSION,
            "protocol_semantic_hash": self.semantic_hash,
            "step_count": self.step_count,
            "mode_sequence": list(self.mode_sequence),
            "display_label": self.recipe_label,
            "steps": [step.to_record() for step in self.steps],
        }


def _validate_heading_split_step(
    features: Mapping[str, Any],
    *,
    step_index: int,
    stimulus_mode_id: int,
    trial_schema_version: int,
    admits_heading_split: bool,
    semantic_parameters: object = None,
) -> None:
    """Refuse or check a reactive heading-split step (agent-contracts #98 r5).

    A step is reactive when ``features.fill.type`` is ``heading_split`` or when it
    carries either reactive-only field (``features.reactive``,
    ``features.fill.style``); each must accompany the others, so a static step
    can never carry half of a reactive declaration unnoticed.
    """

    name = f"trial step {step_index}"
    fill = features.get("fill")
    fill_type = fill.get("type") if isinstance(fill, Mapping) else None
    has_style = isinstance(fill, Mapping) and "style" in fill
    has_reactive = "reactive" in features
    parameters = semantic_parameters if isinstance(semantic_parameters, Mapping) else {}
    semantic_reactive = stimulus_mode_id == HEADING_SPLIT_STIMULUS_MODE_ID and (
        parameters.get("fill_type_id") == HEADING_SPLIT_SEMANTIC_FILL_TYPE_ID
        or "heading_split" in parameters
    )
    if (
        fill_type != HEADING_SPLIT_FILL_TYPE
        and not has_style
        and not has_reactive
        and not semantic_reactive
    ):
        return
    if not admits_heading_split:
        raise ProtocolSemanticContractError(
            f"{name} declares a heading_split reactive fill, which no admission "
            "revision before 6 admits."
        )
    if fill_type != HEADING_SPLIT_FILL_TYPE:
        raise ProtocolSemanticContractError(
            f"{name}.features.reactive and features.fill.style are allowed only "
            "when features.fill.type is 'heading_split'."
        )
    if not has_style or not has_reactive:
        raise ProtocolSemanticContractError(
            f"{name} with fill type heading_split requires features.fill.style "
            "and features.reactive."
        )
    # Trial index v4 is a copy of v3 apart from chaser z_eff, and v5 a copy of
    # v4 apart from chaser role, so all three carry it.
    if trial_schema_version not in (
        PROTOCOL_TRIAL_INDEX_ANGLE_V1_SCHEMA_VERSION,
        PROTOCOL_TRIAL_INDEX_RECIPE_V5_SCHEMA_VERSION,
        PROTOCOL_TRIAL_INDEX_RECIPE_V6_SCHEMA_VERSION,
    ):
        raise ProtocolSemanticContractError(
            f"{name} trial index schema_version for fill type heading_split "
            "must be 3, 4 or 5."
        )
    _require_exact(
        stimulus_mode_id,
        HEADING_SPLIT_STIMULUS_MODE_ID,
        name=f"{name}.stimulus_mode_id for fill type heading_split",
    )
    style = fill.get("style")
    if style in HEADING_SPLIT_RESERVED_FILL_STYLES:
        raise ProtocolSemanticContractError(
            f"{name}.features.fill.style {style!r} is reserved and not admitted "
            "by admission revision 6."
        )
    if style not in HEADING_SPLIT_ADMITTED_FILL_STYLES:
        raise ProtocolSemanticContractError(
            f"{name}.features.fill.style must be one of "
            f"{sorted(HEADING_SPLIT_ADMITTED_FILL_STYLES)}, got {style!r}."
        )
    for key, expected in HEADING_SPLIT_FILL_CONSTANTS.items():
        _require_exact(fill.get(key), expected, name=f"{name}.features.fill.{key}")

    reactive = features.get("reactive")
    if not isinstance(reactive, Mapping):
        raise ProtocolSemanticContractError(
            f"{name}.features.reactive must be one object."
        )
    if set(reactive) != HEADING_SPLIT_REACTIVE_KEYS:
        raise ProtocolSemanticContractError(
            f"{name}.features.reactive must have exactly the keys "
            f"{sorted(HEADING_SPLIT_REACTIVE_KEYS)}."
        )
    for key, expected in HEADING_SPLIT_REACTIVE_CONSTANTS.items():
        _require_exact(reactive[key], expected, name=f"{name}.features.reactive.{key}")
    _require_exact(
        reactive["fill_style"], style, name=f"{name}.features.reactive.fill_style"
    )
    for key, upper in (
        ("minimum_keypoint_confidence", 1.0),
        ("minimum_heading_displacement_degrees", 180.0),
    ):
        value = _require_number(reactive[key], name=f"{name}.features.reactive.{key}")
        if not 0.0 <= value <= upper:
            raise ProtocolSemanticContractError(
                f"{name}.features.reactive.{key} must lie in [0, {upper:g}]."
            )
    held = reactive["maximum_held_heading_updates"]
    if held != "never":
        _require_int(
            held,
            name=f"{name}.features.reactive.maximum_held_heading_updates",
            minimum=1,
        )
    for key, allowed in (
        ("unknown_heading_fallback", HEADING_SPLIT_FALLBACKS),
        ("left_side", HEADING_SPLIT_LEFT_SIDES),
    ):
        if type(reactive[key]) is not str or reactive[key] not in allowed:
            raise ProtocolSemanticContractError(
                f"{name}.features.reactive.{key} must be one of {sorted(allowed)}."
            )
    _validate_heading_split_semantic(parameters, reactive, step_index=step_index)


def _validate_heading_split_semantic(
    parameters: Mapping[str, Any], reactive: Mapping[str, Any], *, step_index: int
) -> None:
    """The semantic identity must declare exactly what the trial index names."""

    name = f"semantic step {step_index}.parameters"
    _require_exact(
        parameters.get("fill_type_id"),
        HEADING_SPLIT_SEMANTIC_FILL_TYPE_ID,
        name=f"{name}.fill_type_id",
    )
    semantic = parameters.get("heading_split")
    if not isinstance(semantic, Mapping) or set(semantic) != HEADING_SPLIT_SEMANTIC_KEYS:
        raise ProtocolSemanticContractError(
            f"{name}.heading_split must have exactly the keys "
            f"{sorted(HEADING_SPLIT_SEMANTIC_KEYS)}."
        )
    _require_exact(
        semantic["module"], reactive["module"], name=f"{name}.heading_split.module"
    )
    _require_exact(
        semantic["maximum_held_heading_updates"],
        reactive["maximum_held_heading_updates"],
        name=f"{name}.heading_split.maximum_held_heading_updates",
    )
    for key, (field, names) in HEADING_SPLIT_SEMANTIC_IDS.items():
        _require_exact(
            semantic[field],
            names.index(reactive[key]),
            name=f"{name}.heading_split.{field} for {reactive[key]!r}",
        )
    for key, unit in HEADING_SPLIT_SEMANTIC_SCALED.items():
        scaled = semantic[key]
        if (
            not isinstance(scaled, Mapping)
            or set(scaled) != {"scale", "unit", "value"}
            or scaled["scale"] != "1e-6"
            or scaled["unit"] != unit
            or type(scaled["value"]) is not int
        ):
            raise ProtocolSemanticContractError(
                f"{name}.heading_split.{key} must be one 1e-6 {unit} scaled integer."
            )
        if scaled["value"] / 10**6 != reactive[key]:
            raise ProtocolSemanticContractError(
                f"{name}.heading_split.{key} differs from the trial index."
            )


def _scaled_mm(value: object, *, name: str, positive: bool) -> None:
    if (
        not isinstance(value, Mapping)
        or set(value) != {"scale", "unit", "value"}
        or type(value["scale"]) is not str
        or value["unit"] != "mm"
        or type(value["value"]) is not int
        or (value["value"] <= 0 if positive else value["value"] < 0)
    ):
        raise ProtocolSemanticContractError(
            f"{name} must be one {'positive' if positive else 'non-negative'} "
            "mm scaled integer."
        )


def _validate_recipe_v3_chaser_parameters(
    parameters: object, *, step_index: int, recipe_v5: bool = False
) -> None:
    """The four chaser fields semantic recipe v3 newly hashes are well formed.

    Recipe v5 replaces ``z_eff`` with ``z_eff_source``; the other three stay.
    Recipes v6 and v7 keep v5's fields (``recipe_v5`` is set for all three).
    """

    name = f"semantic step {step_index}.parameters"
    if not isinstance(parameters, Mapping):
        raise ProtocolSemanticContractError(f"{name} must be one object.")
    if recipe_v5:
        if "z_eff" in parameters:
            raise ProtocolSemanticContractError(
                f"{name}.z_eff must be absent under recipes v5, v6 and v7."
            )
        _require_exact(
            parameters.get("z_eff_source"),
            Z_EFF_SOURCE_ARENA_MEDIA_STACK,
            name=f"{name}.z_eff_source",
        )
    else:
        if "z_eff_source" in parameters:
            raise ProtocolSemanticContractError(
                f"{name}.z_eff_source is allowed only under recipe v5 or v6."
            )
        if "z_eff" not in parameters:
            raise ProtocolSemanticContractError(f"{name}.z_eff is required by recipe v3.")
        if parameters["z_eff"] is not None:
            _scaled_mm(parameters["z_eff"], name=f"{name}.z_eff", positive=True)
    _scaled_mm(
        parameters.get("target_radius"), name=f"{name}.target_radius", positive=False
    )
    chasers = parameters.get("chasers", [])
    if not isinstance(chasers, list):
        raise ProtocolSemanticContractError(f"{name}.chasers must be a list.")
    for chaser_index, chaser in enumerate(chasers):
        label = f"{name}.chasers[{chaser_index}]"
        if not isinstance(chaser, Mapping):
            raise ProtocolSemanticContractError(f"{label} must be one object.")
        if "appearance_drive" in chaser and not isinstance(chaser.get("loom"), Mapping):
            raise ProtocolSemanticContractError(
                f"{label}.loom is required with an appearance_drive under recipe v3."
            )
        program = chaser.get("behavior_program")
        if program is None:
            continue
        phases = program.get("phases") if isinstance(program, Mapping) else None
        if not isinstance(phases, list):
            raise ProtocolSemanticContractError(
                f"{label}.behavior_program.phases must be a list."
            )
        for phase_index, phase in enumerate(phases):
            if not isinstance(phase, Mapping):
                raise ProtocolSemanticContractError(
                    f"{label}.behavior_program.phases[{phase_index}] must be one object."
                )
            reference = phase.get("target_reference")
            if phase.get("type") == "chase" and (
                type(reference) is not str or not reference
            ):
                raise ProtocolSemanticContractError(
                    f"{label}.behavior_program.phases[{phase_index}].target_reference "
                    "is required on a chase phase under recipe v3."
                )


_RELABEL_V2 = (
    '"normalization_policy":"' + PROTOCOL_SEMANTIC_ANGLE_V1_NORMALIZATION_POLICY + '"'
).encode("utf-8")
_RELABEL_V3 = (
    '"normalization_policy":"' + PROTOCOL_SEMANTIC_RECIPE_V3_NORMALIZATION_POLICY + '"'
).encode("utf-8")
_RELABEL_V3_IDENTITY_CLOSE = b"}," + _RELABEL_V3
_RELABEL_V4_IDENTITY_CLOSE = (
    ',"'
    + STIMULUS_RENDER_RATE_KEY
    + '":'
    + str(PRE_V4_STIMULUS_RENDER_RATE_HZ)
    + '},"normalization_policy":"'
    + PROTOCOL_SEMANTIC_RECIPE_V4_NORMALIZATION_POLICY
    + '"'
).encode("utf-8")


def semantic_v2_relabels_to_v3(
    v2_semantic_json_bytes: bytes, v2_semantic_hash: str, v3_semantic_hash: str
) -> bool:
    """Whether a v2 recording may join a v3 protocol_semantic_hash group.

    The relabel pooling rule of agent-contracts pairing revision 2 (Jeremy,
    2026-11-03), over the recorded bytes only, never a re-serialisation: the
    bytes hash to the recorded v2 hash, the v2 policy member occurs exactly
    once, and swapping it for the v3 member yields exactly the v3 hash. It
    holds for label-only protocols and never for a protocol whose v3 identity
    adds chaser fields. Semantic hash only; trial-index and execution-index
    hashes are never joined across policies.
    """

    if type(v2_semantic_json_bytes) is not bytes:
        raise TypeError("semantic_v2_relabels_to_v3 takes the recorded bytes.")
    for value in (v2_semantic_hash, v3_semantic_hash):
        if type(value) is not str or _SHA256_RE.fullmatch(value) is None:
            raise ProtocolSemanticContractError(
                "protocol_semantic_hash must be 'sha256:' plus 64 lowercase hex digits."
            )
    if "sha256:" + sha256(v2_semantic_json_bytes).hexdigest() != v2_semantic_hash:
        return False
    if v2_semantic_json_bytes.count(_RELABEL_V2) != 1:
        return False
    relabeled = v2_semantic_json_bytes.replace(_RELABEL_V2, _RELABEL_V3)
    return "sha256:" + sha256(relabeled).hexdigest() == v3_semantic_hash


def semantic_v3_relabels_to_v4(
    v3_semantic_json_bytes: bytes, v3_semantic_hash: str, v4_semantic_hash: str
) -> bool:
    """Whether a v3 recording may join a v4 protocol_semantic_hash group.

    Pairing revision 3's rule, over the recorded bytes only: the bytes hash to
    the recorded v3 hash, ``},"normalization_policy":"...semantic.v3"`` occurs
    exactly once, and inserting ``"stimulus_render_rate_hz":120`` as the
    identity's last key with the v4 label yields exactly the v4 hash. Only 120
    is ever inserted (every v3 recording ran at 120 Hz), so a v3 recording
    never joins a 240 Hz group. A v2 recording reaches v4 only through
    ``semantic_v2_relabels_to_v3`` first. Semantic hash only.
    """

    if type(v3_semantic_json_bytes) is not bytes:
        raise TypeError("semantic_v3_relabels_to_v4 takes the recorded bytes.")
    for value in (v3_semantic_hash, v4_semantic_hash):
        if type(value) is not str or _SHA256_RE.fullmatch(value) is None:
            raise ProtocolSemanticContractError(
                "protocol_semantic_hash must be 'sha256:' plus 64 lowercase hex digits."
            )
    if "sha256:" + sha256(v3_semantic_json_bytes).hexdigest() != v3_semantic_hash:
        return False
    if v3_semantic_json_bytes.count(_RELABEL_V3_IDENTITY_CLOSE) != 1:
        return False
    relabeled = v3_semantic_json_bytes.replace(
        _RELABEL_V3_IDENTITY_CLOSE, _RELABEL_V4_IDENTITY_CLOSE
    )
    return "sha256:" + sha256(relabeled).hexdigest() == v4_semantic_hash


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def semantic_v5_crosswalks_to_v6(
    v5_semantic_json_bytes: bytes, v5_semantic_hash: str, v6_semantic_hash: str
) -> bool:
    """Whether a v5 recording may join a v6 protocol_semantic_hash group.

    Pairing revision 5's ``relabel_pooling_rule.rule_v5_to_v6`` (a crosswalk,
    not a byte relabel): the recorded bytes hash to the recorded v5 hash and
    are its canonical JSON with the v5 policy; T sets the policy to v6 and
    role "test" on every chaser of every chaser step (stimulus_mode_id 12);
    the canonical bytes of T (sorted keys, ``(",", ":")``, UTF-8, no NaN)
    hash to exactly the v6 hash. Every pre-v6 chaser was a test chaser, so a
    v5 recording never joins a group with a sham, and the render rate stays
    in the identity. Semantic hash only; the v5 trial index is read with every
    chaser as role "test".
    """

    if type(v5_semantic_json_bytes) is not bytes:
        raise TypeError("semantic_v5_crosswalks_to_v6 takes the recorded bytes.")
    for value in (v5_semantic_hash, v6_semantic_hash):
        if type(value) is not str or _SHA256_RE.fullmatch(value) is None:
            raise ProtocolSemanticContractError(
                "protocol_semantic_hash must be 'sha256:' plus 64 lowercase hex digits."
            )
    if "sha256:" + sha256(v5_semantic_json_bytes).hexdigest() != v5_semantic_hash:
        return False
    try:
        document = _parse_object(v5_semantic_json_bytes.decode("utf-8"), name="v5 semantic")
    except (ProtocolSemanticContractError, UnicodeDecodeError):
        return False
    document = json.loads(json.dumps(document))
    if (
        _canonical_json_bytes(document) != v5_semantic_json_bytes
        or document.get("normalization_policy") != PROTOCOL_SEMANTIC_RECIPE_V5_NORMALIZATION_POLICY
    ):
        return False
    identity = document.get("identity")
    steps = identity.get("steps") if isinstance(identity, dict) else None
    if not isinstance(steps, list):
        return False
    document["normalization_policy"] = PROTOCOL_SEMANTIC_RECIPE_V6_NORMALIZATION_POLICY
    for step in steps:
        if not isinstance(step, dict) or step.get("stimulus_mode_id") != CHASER_STIMULUS_MODE_ID:
            continue
        parameters = step.get("parameters")
        chasers = parameters.get("chasers") if isinstance(parameters, dict) else None
        if not isinstance(chasers, list) or any(not isinstance(c, dict) or "role" in c for c in chasers):
            return False
        for chaser in chasers:
            chaser["role"] = CHASER_ROLE_ABSENT_HASHES_AS
    return "sha256:" + sha256(_canonical_json_bytes(document)).hexdigest() == v6_semantic_hash


def _validate_recipe_v4_render_rate(identity: object) -> None:
    rate = identity.get(STIMULUS_RENDER_RATE_KEY) if isinstance(identity, Mapping) else None
    if type(rate) is not int or rate not in ADMITTED_STIMULUS_RENDER_RATES_HZ:
        raise ProtocolSemanticContractError(
            f"identity.{STIMULUS_RENDER_RATE_KEY} must be one JSON integer in "
            f"{sorted(ADMITTED_STIMULUS_RENDER_RATES_HZ)} under recipes v4, v5, v6 and v7."
        )


def _validate_trial_target_z_eff(
    features: Mapping[str, Any], *, step_index: int, trial_schema_version: int
) -> None:
    """Trial index v4 replaces chaser ``target.z_eff_mm`` with ``z_eff_source``;
    v5 keeps it."""

    name = f"trial step {step_index}.features.target"
    target = features.get("target")
    if trial_schema_version in PROTOCOL_TRIAL_INDEX_Z_EFF_SOURCE_SCHEMA_VERSIONS:
        if not isinstance(target, Mapping) or "z_eff_mm" in target:
            raise ProtocolSemanticContractError(
                f"{name} must be one object without z_eff_mm under trial index v4 or v5."
            )
        _require_exact(
            target.get("z_eff_source"),
            Z_EFF_SOURCE_ARENA_MEDIA_STACK,
            name=f"{name}.z_eff_source",
        )
    elif isinstance(target, Mapping) and "z_eff_source" in target:
        raise ProtocolSemanticContractError(
            f"{name}.z_eff_source is allowed only under trial index v4 or v5."
        )


def _chaser_list(container: object, *, name: str) -> list:
    chasers = container.get("chasers", []) if isinstance(container, Mapping) else []
    if not isinstance(chasers, list) or any(not isinstance(c, Mapping) for c in chasers):
        raise ProtocolSemanticContractError(f"{name}.chasers must be a list of objects.")
    return chasers


def _validate_chaser_roles(
    semantic_parameters: object,
    features: Mapping[str, Any],
    *,
    step_index: int,
    stimulus_mode_id: int,
    recipe_v6: bool,
) -> None:
    """Recipes v6 and v7 (``recipe_v6``): every chaser of a chaser step carries
    one role, the same in the semantic identity and the trial index (by list
    position, which is ``chaser_index``); no role anywhere else, and none
    before v6."""

    semantic = _chaser_list(semantic_parameters, name=f"semantic step {step_index}.parameters")
    trial = _chaser_list(features, name=f"trial step {step_index}.features")
    if not recipe_v6 or stimulus_mode_id != CHASER_STIMULUS_MODE_ID:
        if any("role" in chaser for chaser in semantic + trial):
            raise ProtocolSemanticContractError(
                f"step {step_index} chaser role is allowed only on a chaser step "
                "under recipe v6 or v7."
            )
        return
    for label, chasers in (("semantic", semantic), ("trial", trial)):
        for position, chaser in enumerate(chasers):
            role = chaser.get("role")
            if type(role) is not str or role not in CHASER_ROLES:
                raise ProtocolSemanticContractError(
                    f"protocol_chaser_role_invalid: {label} step {step_index} "
                    f"chasers[{position}].role must be one of {list(CHASER_ROLES)}."
                )
    if [c.get("chaser_index") for c in trial] != list(range(len(trial))):
        raise ProtocolSemanticContractError(
            f"trial step {step_index}.features.chasers must be ordered by chaser_index from 0."
        )
    if [c["role"] for c in semantic] != [c["role"] for c in trial]:
        raise ProtocolSemanticContractError(
            f"protocol_chaser_role_semantic_differs: step {step_index} chaser roles "
            "differ between the semantic identity and the trial index."
        )


# semantic_v6.role_rules.intake_recheck (pairing revision 5) and
# semantic_v7.role_rules.intake_recheck (pairing revision 6). Palette's codes
# for Citrus's rules R-role, S1-S6, T1 and N16. N16 shares the code of the
# unified H5 chaser count cap (admission revision 8).
CHASER_ROLE_INTAKE_CODES = MappingProxyType(
    {
        "R-role": "protocol_chaser_role_invalid",
        "S1": "protocol_chaser_sham_not_background_code",
        "S2": "protocol_chaser_sham_with_background_edge_falloff",
        "S3": "protocol_chaser_sham_not_passive",
        "S4": "protocol_chaser_sham_with_appearance",
        "S5": "protocol_chaser_sham_with_proximity_feedback",
        "S6": "protocol_chaser_sham_with_drawn_danger_zone",
        "T1": "protocol_chaser_test_equals_background_code",
        "N16": "protocol_chaser_count_exceeds_rendered_16",
    }
)
# Pairing revision 6 does not apply S3 or T1 to v7 (a v7 sham may move, and a
# test chaser may be displayed in the background's code), and adds N16.
CHASER_ROLE_RULES_NOT_APPLIED_TO_V7 = frozenset({"S3", "T1"})


def _element_rgba8(elements: Mapping[str, Any], key: str, *, where: str) -> list:
    element = elements.get(key)
    color = element.get("resolved_color") if isinstance(element, Mapping) else None
    rgba = color.get("rgba8") if isinstance(color, Mapping) else None
    if (
        not isinstance(rgba, list)
        or len(rgba) != 4
        or any(type(value) is not int or not 0 <= value <= 255 for value in rgba)
    ):
        raise ProtocolSemanticContractError(
            f"protocol_chaser_role_displayed_code_missing: {where} "
            f"features.appearance.elements.{key}.resolved_color.rgba8."
        )
    return rgba


def chaser_role_intake_errors(
    trial_index: Mapping[str, Any], *, recipe_v7: bool = False
) -> list[str]:
    """Every intake-recheck failure of a v6 or v7 trial index, as ``"<rule> <where>"``.

    Port of agent-contracts ``intake_role_errors`` (the reference): sham S1-S6
    and test T1 compare the displayed plain_v1 codes recorded in
    ``features.appearance.elements``; an absent ``proximity_feedback`` or
    ``danger_zone`` block counts as enabled, and an enabled danger zone with
    ``draw`` false is admitted. A missing displayed code is refused outright.
    Under ``recipe_v7`` (pairing revision 6) S3 and T1 are not applied and a
    chaser step with more than 16 chasers fails N16.
    """

    errors: list[str] = []
    for index, step in enumerate(trial_index.get("steps") or []):
        if not isinstance(step, Mapping) or step.get("stimulus_mode_id") != CHASER_STIMULUS_MODE_ID:
            continue
        features = step.get("features")
        features = features if isinstance(features, Mapping) else {}
        appearance = features.get("appearance")
        elements = appearance.get("elements") if isinstance(appearance, Mapping) else None
        elements = elements if isinstance(elements, Mapping) else {}
        chasers = _chaser_list(features, name=f"trial step {index}.features")
        if recipe_v7 and len(chasers) > MAX_RENDERED_CHASERS:
            errors.append(f"N16 steps[{index}]")
        for chaser in chasers:
            k = chaser.get("chaser_index")
            where = f"steps[{index}].chasers[{k}]"
            role = chaser.get("role")
            if type(role) is not str or role not in CHASER_ROLES:
                errors.append(f"R-role {where}")
                continue
            background = _element_rgba8(elements, "background", where=where)
            displayed = _element_rgba8(elements, f"chaser_{k}", where=where)
            if role == "test":
                if displayed == background and not recipe_v7:
                    errors.append(f"T1 {where}")
                continue
            element = elements[f"chaser_{k}"]
            if displayed != background:
                errors.append(f"S1 {where}")
            if features.get("background_edge_falloff") is not None:
                errors.append(f"S2 {where}")
            mode = chaser.get("behavior_mode_id")
            if not recipe_v7 and (type(mode) is not int or mode != PASSIVE_BEHAVIOR_MODE_ID):
                errors.append(f"S3 {where}")
            if "appearance" in chaser or element.get("contrast_profile_digest") is not None:
                errors.append(f"S4 {where}")
            feedback = features.get("proximity_feedback")
            if not isinstance(feedback, Mapping) or feedback.get("enabled") is not False:
                errors.append(f"S5 {where}")
            zone = features.get("danger_zone")
            zone = zone if isinstance(zone, Mapping) else {}
            if (zone.get("enabled") is not False and zone.get("draw") is not False) or (
                "danger_zone" in elements
            ):
                errors.append(f"S6 {where}")
    return errors


def _validate_chaser_role_intake(trial_index: Mapping[str, Any], *, recipe_v7: bool) -> None:
    errors = chaser_role_intake_errors(trial_index, recipe_v7=recipe_v7)
    if errors:
        first = errors[0].split(" ")[0]
        raise ProtocolSemanticContractError(
            f"{CHASER_ROLE_INTAKE_CODES[first]}: trial index v5 fails the chaser "
            f"role intake recheck: {errors}."
        )


_TRIAL_INDEX_V5_VALIDATOR: Any = None


def _validate_trial_index_v5_schema(trial_index: Mapping[str, Any]) -> None:
    """Trial index v5 against Citrus's own schema (pinned by sha256)."""

    global _TRIAL_INDEX_V5_VALIDATOR
    if _TRIAL_INDEX_V5_VALIDATOR is None:
        from importlib.resources import files

        from jsonschema import Draft202012Validator

        name, expected = PROTOCOL_TRIAL_INDEX_V5_SCHEMA
        data = files("fisheye.shared").joinpath("contracts").joinpath(name).read_bytes()
        if sha256(data).hexdigest() != expected:
            raise ProtocolSemanticContractError(f"packaged_contract_drift:{name}")
        _TRIAL_INDEX_V5_VALIDATOR = Draft202012Validator(json.loads(data))
    errors = sorted(
        "/".join(str(part) for part in error.absolute_path) + ": " + error.message
        for error in _TRIAL_INDEX_V5_VALIDATOR.iter_errors(_json_plain(trial_index))
    )
    if errors:
        raise ProtocolSemanticContractError(
            f"protocol_trial_index_v5_schema: {errors[0]}"
        )


def _json_plain(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _json_plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_plain(item) for item in value]
    return value


def validate_protocol_semantic_snapshot(
    *,
    semantic_hash: str,
    semantic_json: str,
    trial_index_json: str,
    trial_index_hash: str | None = None,
    snapshot_schema_version: int = 1,
    snapshot_policy_id: str = "citrus.protocol.snapshot.legacy_v1",
    stimulus_angle_convention: str = LEGACY_CANVAS_ANGLE,
    admits_heading_split: bool = False,
) -> ProtocolSemanticSnapshot:
    """Validate exact producer bytes and return a typed immutable snapshot.

    ``stimulus_angle_convention`` is the convention the recording's admitted
    binding fixed (never read from the payloads). Under
    ``STIMULUS_ANGLE_CONVENTION`` the snapshot must be v2 with semantic policy
    v2, recipe v3 or recipe v4 with trial index v3, recipe v5 with trial
    index v4, or recipe v6 or v7 with trial index v5, each declaring that id
    (recipes v3-v7 also require their well-formed chaser fields, v5-v7
    ``z_eff_source`` in place of ``z_eff``, v4-v7 the integer
    ``identity.stimulus_render_rate_hz``, and v6 and v7 every chaser's role
    plus the role intake recheck (v7: without S3 and T1, with N16) and the
    trial index v5 schema); under the legacy default
    the historical contract applies unchanged. ``admits_heading_split`` is
    likewise fixed by the admitted binding: only admission revision 6 admits a
    reactive heading-split step, and no binding sets it yet.
    """

    angle_v1 = stimulus_angle_convention == STIMULUS_ANGLE_CONVENTION
    if not angle_v1 and stimulus_angle_convention != LEGACY_CANVAS_ANGLE:
        raise ProtocolSemanticContractError(
            "stimulus_angle_convention must be a registered convention id."
        )
    if angle_v1 and snapshot_schema_version != PROTOCOL_SNAPSHOT_SCHEMA_VERSION:
        raise ProtocolSemanticContractError(
            "stimulus angle convention v1 requires Citrus snapshot v2."
        )

    if type(snapshot_schema_version) is not int or snapshot_schema_version not in (1, 2):
        raise ProtocolSemanticContractError(
            "protocol snapshot schema version must be supported v1 or v2."
        )
    if snapshot_schema_version == PROTOCOL_SNAPSHOT_SCHEMA_VERSION:
        _require_exact(
            snapshot_policy_id,
            PROTOCOL_SNAPSHOT_POLICY_ID,
            name="protocol snapshot policy_id",
        )

    match = _SHA256_RE.fullmatch(semantic_hash)
    if match is None:
        raise ProtocolSemanticContractError(
            "protocol_semantic_hash must be 'sha256:' plus 64 lowercase hex digits."
        )
    observed = sha256(semantic_json.encode("utf-8")).hexdigest()
    if observed != match.group(1):
        raise ProtocolSemanticContractError(
            "protocol_semantic_json bytes do not match protocol_semantic_hash."
        )

    semantic = _parse_object(semantic_json, name="protocol_semantic_json")
    _require_exact(
        semantic.get("schema_id"),
        PROTOCOL_SEMANTIC_SCHEMA_ID,
        name="protocol_semantic_json.schema_id",
    )
    _require_exact(
        semantic.get("schema_version"),
        PROTOCOL_SEMANTIC_SCHEMA_VERSION,
        name="protocol_semantic_json.schema_version",
    )
    semantic_policy = semantic.get("normalization_policy")
    # Recipes v4-v7 hash everything v3 does (v5-v7 with z_eff_source in
    # place of z_eff), so they carry v3's chaser checks; v6 adds chaser role,
    # and v7 is v6's identity under a new label (pairing revision 6).
    recipe_v7 = angle_v1 and semantic_policy == PROTOCOL_SEMANTIC_RECIPE_V7_NORMALIZATION_POLICY
    recipe_v6 = recipe_v7 or (
        angle_v1 and semantic_policy == PROTOCOL_SEMANTIC_RECIPE_V6_NORMALIZATION_POLICY
    )
    recipe_v5 = recipe_v6 or (
        angle_v1 and semantic_policy == PROTOCOL_SEMANTIC_RECIPE_V5_NORMALIZATION_POLICY
    )
    recipe_v4 = recipe_v5 or (
        angle_v1 and semantic_policy == PROTOCOL_SEMANTIC_RECIPE_V4_NORMALIZATION_POLICY
    )
    if recipe_v4 or (
        angle_v1 and semantic_policy == PROTOCOL_SEMANTIC_RECIPE_V3_NORMALIZATION_POLICY
    ):
        recipe_v3 = True
    else:
        recipe_v3 = False
        _require_exact(
            semantic_policy,
            PROTOCOL_SEMANTIC_ANGLE_V1_NORMALIZATION_POLICY
            if angle_v1
            else PROTOCOL_SEMANTIC_NORMALIZATION_POLICY,
            name="protocol_semantic_json.normalization_policy",
        )

    trial = _parse_object(trial_index_json, name="protocol_trial_index_json")
    _require_exact(
        trial.get("schema_id"),
        PROTOCOL_TRIAL_INDEX_SCHEMA_ID,
        name="protocol_trial_index_json.schema_id",
    )
    trial_schema_version = _require_int(
        trial.get("schema_version"),
        name="protocol_trial_index_json.schema_version",
        minimum=1,
    )
    if angle_v1:
        expected_trial_version, expected_trial_policy = (
            PROTOCOL_TRIAL_INDEX_BY_ANGLE_V1_POLICY[semantic_policy]
        )
        _require_exact(
            trial_schema_version,
            expected_trial_version,
            name="protocol_trial_index_json.schema_version",
        )
        _require_exact(
            trial.get("normalization_policy"),
            expected_trial_policy,
            name="protocol_trial_index_json.normalization_policy",
        )
        for name, payload in (
            ("protocol_semantic_json", semantic),
            ("protocol_trial_index_json", trial),
        ):
            _require_exact(
                payload.get("stimulus_angle_convention"),
                STIMULUS_ANGLE_CONVENTION,
                name=f"{name}.stimulus_angle_convention",
            )
    else:
        if trial_schema_version not in PROTOCOL_TRIAL_INDEX_SCHEMA_VERSIONS:
            raise ProtocolSemanticContractError(
                "protocol_trial_index_json.schema_version is unsupported."
            )
        expected_trial_schema_version = 2 if snapshot_schema_version == 2 else 1
        _require_exact(
            trial_schema_version,
            expected_trial_schema_version,
            name="protocol_trial_index_json.schema_version",
        )
        _require_exact(
            trial.get("normalization_policy"),
            PROTOCOL_TRIAL_INDEX_NORMALIZATION_POLICIES[trial_schema_version],
            name="protocol_trial_index_json.normalization_policy",
        )
    _require_exact(
        trial.get("protocol_semantic_hash"),
        semantic_hash,
        name="protocol_trial_index_json.protocol_semantic_hash",
    )

    identity = semantic.get("identity")
    if recipe_v4:
        _validate_recipe_v4_render_rate(identity)
    elif isinstance(identity, Mapping) and STIMULUS_RENDER_RATE_KEY in identity:
        raise ProtocolSemanticContractError(
            f"identity.{STIMULUS_RENDER_RATE_KEY} is allowed only under recipe v4, v5, v6 or v7."
        )
    semantic_steps = identity.get("steps") if isinstance(identity, Mapping) else None
    trial_steps = trial.get("steps")
    if not isinstance(semantic_steps, list) or not isinstance(trial_steps, list):
        raise ProtocolSemanticContractError(
            "semantic identity and trial index must each contain an ordered steps array."
        )
    if len(semantic_steps) != len(trial_steps):
        raise ProtocolSemanticContractError(
            "semantic identity and trial index contain different step counts."
        )
    if not semantic_steps:
        raise ProtocolSemanticContractError(
            "semantic identity and trial index must contain at least one step."
        )

    steps: list[ProtocolStepIdentity] = []
    for expected_index, (semantic_step, trial_step) in enumerate(
        zip(semantic_steps, trial_steps)
    ):
        if not isinstance(semantic_step, Mapping) or not isinstance(trial_step, Mapping):
            raise ProtocolSemanticContractError(
                "protocol semantic steps must contain JSON objects."
            )
        trial_step_index = _require_int(
            trial_step.get("step_index"),
            name=f"trial step {expected_index}.step_index",
            minimum=0,
        )
        _require_exact(
            trial_step_index,
            expected_index,
            name=f"trial step {expected_index}.step_index",
        )
        semantic_mode_id = _require_int(
            semantic_step.get("stimulus_mode_id"),
            name=f"semantic step {expected_index}.stimulus_mode_id",
        )
        trial_mode_id = _require_int(
            trial_step.get("stimulus_mode_id"),
            name=f"trial step {expected_index}.stimulus_mode_id",
        )
        _require_exact(
            trial_mode_id,
            semantic_mode_id,
            name=f"trial step {expected_index}.stimulus_mode_id",
        )
        semantic_duration_s = _duration_seconds(
            semantic_step.get("duration"),
            name=f"semantic step {expected_index}.duration",
        )
        trial_duration_s = _require_number(
            trial_step.get("duration_s"),
            name=f"trial step {expected_index}.duration_s",
        )
        if trial_duration_s < 0:
            raise ProtocolSemanticContractError(
                f"trial step {expected_index}.duration_s must be non-negative."
            )
        if not math.isclose(
            semantic_duration_s,
            trial_duration_s,
            rel_tol=0.0,
            abs_tol=1e-9,
        ):
            raise ProtocolSemanticContractError(
                f"semantic and trial-index durations differ for step {expected_index}."
            )
        stimulus_mode = trial_step.get("stimulus_mode")
        stimulus_family = trial_step.get("stimulus_family")
        index_status = trial_step.get("index_status")
        if (
            type(stimulus_mode) is not str
            or not stimulus_mode
            or stimulus_mode != stimulus_mode.strip()
            or stimulus_mode != stimulus_mode.upper()
            or type(stimulus_family) is not str
            or not stimulus_family
            or stimulus_family != stimulus_family.strip()
            or stimulus_family != stimulus_family.lower()
            or type(index_status) is not str
            or not index_status
            or index_status != index_status.strip()
            or index_status != index_status.lower()
        ):
            raise ProtocolSemanticContractError(
                f"trial step {expected_index} lacks canonical mode, family, or index status."
            )
        expected_mode = STIMULUS_MODE.get(semantic_mode_id)
        if expected_mode is None:
            raise ProtocolSemanticContractError(
                f"semantic step {expected_index} uses unknown stimulus_mode_id "
                f"{semantic_mode_id}."
            )
        _require_exact(
            stimulus_mode,
            expected_mode,
            name=f"trial step {expected_index}.stimulus_mode",
        )
        expected_family = {4: "solid_color", 12: "chaser", 22: "solid_color"}.get(
            semantic_mode_id
        )
        if expected_family is not None:
            _require_exact(
                stimulus_family,
                expected_family,
                name=f"trial step {expected_index}.stimulus_family",
            )
        features = trial_step.get("features")
        if not isinstance(features, Mapping):
            raise ProtocolSemanticContractError(
                f"trial step {expected_index}.features must be one object."
            )
        _validate_heading_split_step(
            features,
            step_index=expected_index,
            stimulus_mode_id=semantic_mode_id,
            trial_schema_version=trial_schema_version,
            admits_heading_split=admits_heading_split,
            semantic_parameters=semantic_step.get("parameters"),
        )
        if recipe_v3 and semantic_mode_id == CHASER_STIMULUS_MODE_ID:
            _validate_recipe_v3_chaser_parameters(
                semantic_step.get("parameters"),
                step_index=expected_index,
                recipe_v5=recipe_v5,
            )
        if angle_v1 and semantic_mode_id == CHASER_STIMULUS_MODE_ID:
            _validate_trial_target_z_eff(
                features, step_index=expected_index, trial_schema_version=trial_schema_version
            )
        _validate_chaser_roles(
            semantic_step.get("parameters"),
            features,
            step_index=expected_index,
            stimulus_mode_id=semantic_mode_id,
            recipe_v6=recipe_v6,
        )
        if semantic_mode_id == 4:
            parameters = semantic_step.get("parameters")
            if not isinstance(parameters, Mapping):
                raise ProtocolSemanticContractError(
                    f"semantic step {expected_index}.parameters must be one object."
                )
            _require_exact(
                parameters.get("color_type_id"),
                0,
                name=f"semantic step {expected_index}.parameters.color_type_id",
            )
        if semantic_mode_id == SOLID_COLOR_STIMULUS_MODE_ID:
            _validate_solid_color_features(
                features,
                parameters=semantic_step.get("parameters"),
                step_index=expected_index,
            )
        display_context = _display_context(
            stimulus_family=stimulus_family,
            stimulus_mode=stimulus_mode,
            features=features,
        )
        if semantic_mode_id == 4 and display_context != "solid_black":
            raise ProtocolSemanticContractError(
                f"semantic step {expected_index} lacks consistent sRGB black evidence."
            )
        steps.append(
            ProtocolStepIdentity(
                step_index=expected_index,
                stimulus_mode_id=trial_mode_id,
                stimulus_mode=stimulus_mode,
                stimulus_family=stimulus_family,
                duration_s=trial_duration_s,
                index_status=index_status,
                display_context=display_context,
                resolved_color_rgba8=_optional_rgba8(features),
            )
        )

    if recipe_v6:
        # Palette does not trust Citrus's load check alone (pairing revision 5
        # intake_recheck; revision 6's for v7), then Citrus's own trial index
        # v5 schema.
        _validate_chaser_role_intake(trial, recipe_v7=recipe_v7)
        _validate_trial_index_v5_schema(trial)

    computed_trial_hash = "sha256:" + sha256(
        trial_index_json.encode("utf-8")
    ).hexdigest()
    if snapshot_schema_version == PROTOCOL_SNAPSHOT_SCHEMA_VERSION:
        if trial_index_hash is None:
            raise ProtocolSemanticContractError(
                "Citrus snapshot v2 requires protocol_trial_index_hash."
            )
        if _SHA256_RE.fullmatch(trial_index_hash) is None:
            raise ProtocolSemanticContractError(
                "protocol_trial_index_hash must be 'sha256:' plus 64 lowercase hex digits."
            )
        _require_exact(
            trial_index_hash,
            computed_trial_hash,
            name="protocol_trial_index_hash",
        )
        trial_integrity_status = TRIAL_INDEX_INTEGRITY_PRODUCER
    else:
        if trial_index_hash is not None:
            raise ProtocolSemanticContractError(
                "Legacy snapshot v1 must not be relabeled with a producer trial-index hash."
            )
        trial_integrity_status = TRIAL_INDEX_INTEGRITY_LOCAL

    return ProtocolSemanticSnapshot(
        semantic_hash=semantic_hash,
        semantic_json=semantic_json,
        trial_index_json=trial_index_json,
        trial_index_sha256=computed_trial_hash,
        trial_index_schema_version=trial_schema_version,
        trial_index_integrity_status=trial_integrity_status,
        snapshot_schema_version=snapshot_schema_version,
        snapshot_policy_id=snapshot_policy_id,
        steps=tuple(steps),
        semantic_payload=_freeze_json(semantic),  # type: ignore[arg-type]
        trial_index_payload=_freeze_json(trial),  # type: ignore[arg-type]
    )


def _materialized_utf8_array(group: Any, name: str) -> str:
    try:
        values = np.asarray(group[name][:])
    except (KeyError, TypeError) as exc:
        raise ProtocolSemanticContractError(
            f"Materialized protocol semantic snapshot lacks {name!r}."
        ) from exc
    if values.dtype != np.dtype(np.uint8) or values.ndim != 1:
        raise ProtocolSemanticContractError(
            f"Materialized protocol semantic snapshot {name!r} must be "
            "one-dimensional uint8."
        )
    try:
        return values.tobytes().decode("utf-8")
    except (TypeError, UnicodeDecodeError, ValueError) as exc:
        raise ProtocolSemanticContractError(
            f"Materialized protocol semantic snapshot {name!r} is not exact "
            "UTF-8 bytes."
        ) from exc


def _materialized_group_keys(group: Any) -> set[str]:
    try:
        return {str(name) for name in group.group_keys()}
    except Exception:
        try:
            return {
                str(name)
                for name in group.keys()
                if hasattr(group[name], "attrs") and not hasattr(group[name], "dtype")
            }
        except Exception as exc:  # pragma: no cover - defensive adapter boundary
            raise ProtocolSemanticContractError(
                "Materialized protocol semantic group inventory is unreadable."
            ) from exc


def read_materialized_protocol_semantic_snapshot(
    run_group: Any,
) -> ProtocolSemanticSnapshot:
    """Reload one exact verified Palette semantic snapshot and step binding.

    The caller chooses consolidated or unconsolidated traversal when opening
    ``run_group``.  This reader never repairs storage and accepts only the
    complete ``verified`` state; legacy or partially materialized runs are not
    semantic authorities.
    """

    attrs = run_group.attrs
    if attrs.get("protocol_semantic_status") != "verified":
        raise ProtocolSemanticContractError(
            "Materialized stimulus run is not a verified semantic authority."
        )
    semantic_attr_names = {
        "protocol_semantic_hash",
        "protocol_semantic_snapshot_path",
        "protocol_recipe_schema_id",
        "protocol_recipe_schema_version",
        "protocol_recipe_step_count",
        "protocol_recipe_mode_sequence",
        "protocol_recipe_label",
    }
    missing_attrs = sorted(name for name in semantic_attr_names if name not in attrs)
    if missing_attrs or "protocol_semantic_snapshot" not in run_group:
        missing = missing_attrs + (
            []
            if "protocol_semantic_snapshot" in run_group
            else ["protocol_semantic_snapshot"]
        )
        raise ProtocolSemanticContractError(
            "Verified stimulus run has partial semantic storage; missing "
            + ", ".join(missing)
            + "."
        )
    if attrs.get("protocol_semantic_snapshot_path") != "protocol_semantic_snapshot":
        raise ProtocolSemanticContractError(
            "Verified stimulus run points at an unexpected semantic snapshot path."
        )
    semantic_hash = attrs.get("protocol_semantic_hash")
    if type(semantic_hash) is not str:
        raise ProtocolSemanticContractError(
            "Verified stimulus run lacks an exact semantic hash."
        )
    snapshot_group = run_group["protocol_semantic_snapshot"]
    source_snapshot_schema_version = snapshot_group.attrs.get(
        "source_snapshot_schema_version",
        1,
    )
    if type(source_snapshot_schema_version) is not int:
        raise ProtocolSemanticContractError(
            "Materialized protocol snapshot has malformed source schema version."
        )
    source_snapshot_policy_id = snapshot_group.attrs.get(
        "source_snapshot_policy_id",
        "citrus.protocol.snapshot.legacy_v1",
    )
    if type(source_snapshot_policy_id) is not str:
        raise ProtocolSemanticContractError(
            "Materialized protocol snapshot has malformed source policy."
        )
    snapshot = validate_protocol_semantic_snapshot(
        semantic_hash=semantic_hash,
        semantic_json=_materialized_utf8_array(
            snapshot_group,
            "protocol_semantic_json_utf8",
        ),
        trial_index_json=_materialized_utf8_array(
            snapshot_group,
            "protocol_trial_index_json_utf8",
        ),
        trial_index_hash=(
            snapshot_group.attrs.get("protocol_trial_index_hash")
            if source_snapshot_schema_version == 2
            else None
        ),
        snapshot_schema_version=source_snapshot_schema_version,
        snapshot_policy_id=source_snapshot_policy_id,
    )
    recipe = snapshot.recipe_record()
    if (
        snapshot_group.attrs.get("schema_id")
        != PALETTE_PROTOCOL_SNAPSHOT_SCHEMA_ID
        or snapshot_group.attrs.get("schema_version")
        != PALETTE_PROTOCOL_SNAPSHOT_SCHEMA_VERSION
        or snapshot_group.attrs.get("source") != "citrus_h5_protocol_snapshot"
        or snapshot_group.attrs.get("protocol_semantic_hash") != semantic_hash
        or snapshot_group.attrs.get("protocol_trial_index_sha256")
        != snapshot.trial_index_sha256
        or snapshot_group.attrs.get("protocol_trial_index_integrity_status")
        != snapshot.trial_index_integrity_status
        or snapshot_group.attrs.get("source_snapshot_schema_version")
        != snapshot.snapshot_schema_version
        or snapshot_group.attrs.get("source_snapshot_policy_id")
        != snapshot.snapshot_policy_id
        or snapshot_group.attrs.get("source_trial_index_schema_version")
        != snapshot.trial_index_schema_version
        or snapshot_group.attrs.get("recipe") != recipe
        or attrs.get("protocol_recipe_schema_id")
        != PALETTE_PROTOCOL_RECIPE_SCHEMA_ID
        or attrs.get("protocol_recipe_schema_version")
        != PALETTE_PROTOCOL_RECIPE_SCHEMA_VERSION
        or attrs.get("protocol_recipe_step_count") != snapshot.step_count
        or list(attrs.get("protocol_recipe_mode_sequence", []))
        != list(snapshot.mode_sequence)
        or attrs.get("protocol_recipe_label") != snapshot.recipe_label
    ):
        raise ProtocolSemanticContractError(
            "Materialized protocol semantic attrs differ from the exact snapshot."
        )
    if snapshot.trial_index_integrity_status == TRIAL_INDEX_INTEGRITY_PRODUCER:
        if snapshot_group.attrs.get("protocol_trial_index_hash") != (
            snapshot.trial_index_sha256
        ):
            raise ProtocolSemanticContractError(
                "Materialized producer trial-index hash differs from the snapshot."
            )
    elif snapshot_group.attrs.get("palette_computed_trial_index_sha256") != (
        snapshot.trial_index_sha256
    ):
        raise ProtocolSemanticContractError(
            "Materialized Palette trial-index digest differs from the snapshot."
        )

    steps_group = run_group.get("steps")
    if steps_group is None:
        raise ProtocolSemanticContractError(
            "Verified protocol semantic snapshot has no materialized steps."
        )
    expected_names = {f"step_{step.step_index}" for step in snapshot.steps}
    if _materialized_group_keys(steps_group) != expected_names:
        raise ProtocolSemanticContractError(
            "Materialized stimulus steps differ from the exact semantic recipe."
        )
    if (
        steps_group.attrs.get("protocol_semantic_status") != "verified"
        or steps_group.attrs.get("protocol_semantic_hash") != semantic_hash
        or steps_group.attrs.get("protocol_recipe_step_count")
        != snapshot.step_count
        or list(steps_group.attrs.get("protocol_recipe_mode_sequence", []))
        != list(snapshot.mode_sequence)
    ):
        raise ProtocolSemanticContractError(
            "Materialized stimulus steps lack verified semantic parent binding."
        )
    for identity in snapshot.steps:
        step_attrs = steps_group[f"step_{identity.step_index}"].attrs
        expected_color = (
            list(identity.resolved_color_rgba8)
            if identity.resolved_color_rgba8 is not None
            else None
        )
        try:
            duration_s = float(step_attrs.get("duration_s"))
        except (TypeError, ValueError) as exc:
            raise ProtocolSemanticContractError(
                "Materialized stimulus step has malformed duration at "
                f"step_index={identity.step_index}."
            ) from exc
        if (
            step_attrs.get("protocol_semantic_status") != "verified"
            or step_attrs.get("protocol_semantic_hash") != semantic_hash
            or step_attrs.get("protocol_semantic_step_index")
            != identity.step_index
            or step_attrs.get("protocol_semantic_step_ref")
            != f"protocol_semantic_snapshot@recipe.steps[{identity.step_index}]"
            or step_attrs.get("step_index") != identity.step_index
            or step_attrs.get("stimulus_mode_id") != identity.stimulus_mode_id
            or step_attrs.get("stimulus_mode") != identity.stimulus_mode
            or not math.isclose(
                duration_s,
                identity.duration_s,
                rel_tol=0.0,
                abs_tol=1e-9,
            )
            or step_attrs.get("stimulus_family") != identity.stimulus_family
            or step_attrs.get("protocol_trial_index_status")
            != identity.index_status
            or step_attrs.get("display_context") != identity.display_context
            or step_attrs.get("resolved_color_rgba8") != expected_color
        ):
            raise ProtocolSemanticContractError(
                "Materialized stimulus step semantic binding differs from the "
                f"exact snapshot at step_index={identity.step_index}."
            )
    return snapshot


def read_protocol_semantic_snapshot(
    h5: h5py.File,
) -> ProtocolSemanticSnapshot | None:
    """Read a modern Citrus contract or return ``None`` for a true legacy file.

    A partially present contract is corruption, not legacy absence.
    """

    paths = (
        PROTOCOL_SEMANTIC_HASH_H5_PATH,
        PROTOCOL_SEMANTIC_JSON_H5_PATH,
        PROTOCOL_TRIAL_INDEX_JSON_H5_PATH,
    )
    present = tuple(path in h5 for path in paths)
    if not any(present):
        return None
    if not all(present):
        missing = [path for path, available in zip(paths, present) if not available]
        raise ProtocolSemanticContractError(
            "Citrus protocol semantic contract is partial; missing "
            + ", ".join(missing)
            + "."
        )
    group = h5.get("/protocol_snapshot")
    if group is None:
        raise ProtocolSemanticContractError(
            "Citrus protocol semantic datasets lack /protocol_snapshot."
        )
    raw_schema_version = group.attrs.get("schema_version")
    if raw_schema_version is None:
        snapshot_schema_version = 1
        snapshot_policy_id = "citrus.protocol.snapshot.legacy_v1"
        trial_index_hash = None
        if PROTOCOL_TRIAL_INDEX_HASH_H5_PATH in h5:
            raise ProtocolSemanticContractError(
                "Legacy Citrus protocol snapshot unexpectedly contains a v2 "
                "trial-index hash."
            )
    else:
        if hasattr(raw_schema_version, "item"):
            raw_schema_version = raw_schema_version.item()
        snapshot_schema_version = _require_int(
            raw_schema_version,
            name="/protocol_snapshot@schema_version",
            minimum=1,
        )
        if snapshot_schema_version != PROTOCOL_SNAPSHOT_SCHEMA_VERSION:
            raise ProtocolSemanticContractError(
                "Citrus protocol snapshot schema version is unsupported."
            )
        _require_exact(
            _decode_scalar_text(
                group.attrs.get("schema_id"),
                name="/protocol_snapshot@schema_id",
            ),
            PROTOCOL_SNAPSHOT_SCHEMA_ID,
            name="/protocol_snapshot@schema_id",
        )
        snapshot_policy_id = _decode_scalar_text(
            group.attrs.get("policy_id"),
            name="/protocol_snapshot@policy_id",
        )
        _require_exact(
            snapshot_policy_id,
            PROTOCOL_SNAPSHOT_POLICY_ID,
            name="/protocol_snapshot@policy_id",
        )
        contract_status = _decode_scalar_text(
            group.attrs.get("contract_status"),
            name="/protocol_snapshot@contract_status",
        )
        if contract_status != PROTOCOL_SNAPSHOT_VALID_STATUS:
            raise ProtocolSemanticContractError(
                "Citrus snapshot v2 semantic identity is unavailable because "
                f"contract_status={contract_status!r}."
            )
        if PROTOCOL_TRIAL_INDEX_HASH_H5_PATH not in h5:
            raise ProtocolSemanticContractError(
                "Citrus snapshot v2 is missing protocol_trial_index_hash."
            )
        trial_index_hash = _decode_scalar_text(
            h5[PROTOCOL_TRIAL_INDEX_HASH_H5_PATH][()],
            name=PROTOCOL_TRIAL_INDEX_HASH_H5_PATH,
        )

    values = [_decode_scalar_text(h5[path][()], name=path) for path in paths]
    return validate_protocol_semantic_snapshot(
        semantic_hash=values[0],
        semantic_json=values[1],
        trial_index_json=values[2],
        trial_index_hash=trial_index_hash,
        snapshot_schema_version=snapshot_schema_version,
        snapshot_policy_id=snapshot_policy_id,
    )


__all__ = [
    "PALETTE_PROTOCOL_RECIPE_SCHEMA_ID",
    "PALETTE_PROTOCOL_RECIPE_SCHEMA_VERSION",
    "PALETTE_PROTOCOL_SNAPSHOT_SCHEMA_ID",
    "PALETTE_PROTOCOL_SNAPSHOT_SCHEMA_VERSION",
    "PROTOCOL_SEMANTIC_HASH_H5_PATH",
    "PROTOCOL_SEMANTIC_JSON_H5_PATH",
    "PROTOCOL_SEMANTIC_RECIPE_V3_NORMALIZATION_POLICY",
    "PROTOCOL_SEMANTIC_RECIPE_V4_NORMALIZATION_POLICY",
    "PROTOCOL_SEMANTIC_RECIPE_V5_NORMALIZATION_POLICY",
    "PROTOCOL_SEMANTIC_RECIPE_V6_NORMALIZATION_POLICY",
    "PROTOCOL_SEMANTIC_RECIPE_V7_NORMALIZATION_POLICY",
    "PROTOCOL_SEMANTIC_CHASER_ROLE_POLICIES",
    "MAX_RENDERED_CHASERS",
    "PROTOCOL_SEMANTIC_Z_EFF_SOURCE_POLICIES",
    "CHASER_ROLES",
    "CHASER_ROLE_INTAKE_CODES",
    "PROTOCOL_TRIAL_INDEX_BY_ANGLE_V1_POLICY",
    "Z_EFF_SOURCE_ARENA_MEDIA_STACK",
    "ADMITTED_STIMULUS_RENDER_RATES_HZ",
    "PRE_V4_STIMULUS_RENDER_RATE_HZ",
    "PROTOCOL_TRIAL_INDEX_JSON_H5_PATH",
    "PROTOCOL_TRIAL_INDEX_HASH_H5_PATH",
    "TRIAL_INDEX_INTEGRITY_LOCAL",
    "TRIAL_INDEX_INTEGRITY_PRODUCER",
    "ProtocolSemanticContractError",
    "ProtocolSemanticSnapshot",
    "ProtocolStepIdentity",
    "read_materialized_protocol_semantic_snapshot",
    "read_protocol_semantic_snapshot",
    "semantic_v2_relabels_to_v3",
    "semantic_v3_relabels_to_v4",
    "semantic_v5_crosswalks_to_v6",
    "chaser_role_intake_errors",
    "validate_protocol_semantic_snapshot",
]
