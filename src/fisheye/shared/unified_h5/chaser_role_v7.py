"""Semantic v7 runtime chaser-role rules and the chaser count cap (admission revision 8).

agent-contracts ``citrus-palette/unified_h5_admission_v8.json`` (merge
8b91ea1b) adds three things this module checks:

- ``versions.semantic_v7_runtime``: semantic v7 (the moving sham) is admitted
  only under the ``sham_ring_v1`` binding, and under v7 every chase trial row,
  every ``CHASER_*`` event and ``/protocol/planned/chaser`` carry the runtime
  ``chaser_index`` / ``chaser_role`` exactly as the sealed protocol trial
  index names them. Under v6 and earlier ``chaser_role`` is refused at the
  top level of any parseable event or trial details.
- ``versions.chaser_count_cap``: a chaser step with more than 16 chasers, a
  chaser step whose chaser count is unknown, and a semantic identity step
  whose chaser count differs.

Every rule refuses the whole file (fail closed): no row is skipped, repaired
or admitted on its own. A rule whose inputs are absent or unreadable refuses
with that rule's code. One exception, by Jeremy's 2026-12-08 decision
(agent-contracts #155, merged ``8ae7f502``): under bindings older than ``sham_ring_v1``,
``protocol_chaser_count_semantic_differs`` admits the file and is returned as
an admission flag.

The ``details_json`` ``chaser_role`` is an admission-checked copy of the
sealed role, never the authority: a consumer of chaser rows, chase trials or
``CHASER_*`` events of a v6 or v7 recording splits arms by the sealed role in
the protocol trial index, joined on (step, chaser_index).
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
import json
import math
import re

import h5py
import numpy as np

from fisheye.shared.protocol_semantic_contract import (
    CHASER_ROLES,
    MAX_RENDERED_CHASERS,
    PROTOCOL_SEMANTIC_RECIPE_V7_NORMALIZATION_POLICY,
)

from .common import require
from .hdf5_types import iter_blocks
from .schema import _contract, read_json

SEMANTIC_V7 = PROTOCOL_SEMANTIC_RECIPE_V7_NORMALIZATION_POLICY
SHAM_RING_CATALOG = "sham_ring_v1"
SEMANTIC_JSON = "/protocol/authored/protocol_semantic_json"
TRIAL_INDEX_JSON = "/protocol/authored/protocol_trial_index_json"
EVENTS = "/events/records"
TRIALS = "/trials/trial_index"
EVENT_ENUM = "/definitions/enums/events"
TRIAL_KIND_ENUM = "/definitions/enums/runtime_trial_kinds"
END_REASON_ENUM = "/definitions/enums/runtime_trial_end_reasons"
PLANNED = "/protocol/planned/chaser/planned"
EVENT_TABLE = "chaser_event_classes_v7.json"

# Chase rows: runtime trial kinds 1 CHASER_CHASE and 2 CHASER_BEHAVIOR_EPISODE.
CHASE_TRIAL_KINDS = {1: "CHASER_CHASE", 2: "CHASER_BEHAVIOR_EPISODE"}
SESSION_END_ID = 7
SESSION_END_NAME = "SESSION_END"
SESSION_END_REASONS = ("SESSION_END", "SESSION_ENDED")
SCHEDULE_PLANNED_ID = 114
FIXED_SCHEDULE_MODE = "fixed_n_min_gap_v1"
SCHEDULE_PLANNED_KEYS = frozenset(
    {
        "schema_version",
        "schedule_mode",
        "chaser_index",
        "n_chases",
        "planned_onsets_s_training",
        "planned_group_parent",
        "effective_wander_rng_seed",
    }
)
CHASER_KEYS = ("chaser_index", "chaser_role")
STEP_NAME = re.compile(r"step_(0|[1-9][0-9]*)\Z")

COUNT_EXCEEDS = "protocol_chaser_count_exceeds_rendered_16"
COUNT_UNKNOWN = "protocol_chaser_count_unknown"
COUNT_SEMANTIC_DIFFERS = "protocol_chaser_count_semantic_differs"
CHASER_PARAMS_TYPE = "ProtocolChaserParams"


# --- helpers ---------------------------------------------------------------------


def _is_int(value: object) -> bool:
    return type(value) is int


def _same(left: object, right: object) -> bool:
    """JSON equality that never equates a boolean with an integer."""

    return type(left) is type(right) and left == right


def _text(raw) -> str | None:
    """A null-terminated UTF-8 field as text, or None when it is not UTF-8."""

    try:
        return bytes(raw).split(b"\0", 1)[0].decode("utf-8")
    except UnicodeDecodeError:
        return None


def _parse_object(raw) -> dict | None:
    """The whole UTF-8 text as one JSON object, or None.

    Duplicate keys and non-finite constants do not parse.
    """

    value = _text(raw)
    if value is None:
        return None

    def pairs(items):
        result = {}
        for key, item in items:
            if key in result:
                raise ValueError("duplicate key")
            result[key] = item
        return result

    def constant(_name):
        raise ValueError("non-finite constant")

    try:
        parsed = json.loads(value, object_pairs_hook=pairs, parse_constant=constant)
    except (ValueError, RecursionError):
        return None
    return parsed if type(parsed) is dict else None


def _enum(h5, path: str, code: str) -> dict[int, str]:
    require(path in h5 and isinstance(h5[path], h5py.Dataset), f"{code}:enum_missing:{path}")
    names: dict[int, str] = {}
    for _, block in iter_blocks(h5[path]):
        for identifier, name in zip(block["id"].tolist(), block["name"]):
            text = _text(name)
            require(text is not None, f"{code}:enum_unreadable:{path}")
            names[int(identifier)] = text
    return names


@lru_cache(maxsize=1)
def event_classes() -> dict[int, tuple[str, str]]:
    """The pinned v7 event table: event_type_id -> (event_name, class)."""

    table = _contract(EVENT_TABLE)
    require(
        table.get("schema_id") == "citrus.chaser_event_classes"
        and table.get("key") == "event_type_id"
        and table.get("semantic_policy") == SEMANTIC_V7,
        "v7_chaser_event_unlisted:event_table",
    )
    result = {}
    for entry in table["events"]:
        result[int(entry["event_type_id"])] = (entry["event_name"], entry["class"])
    return result


def semantic_policy(h5) -> str | None:
    """The file's semantic normalization_policy, or None without a semantic identity."""

    if SEMANTIC_JSON not in h5:
        return None
    document = read_json(h5, SEMANTIC_JSON)
    policy = document.get("normalization_policy")
    return policy if isinstance(policy, str) else None


def _chaser_steps(trial_index: Mapping, code: str) -> dict[int, list]:
    """step_index -> the step's ``features.chasers`` for every chaser step."""

    steps = trial_index.get("steps")
    require(isinstance(steps, list), f"{code}:trial_index_steps")
    result: dict[int, list] = {}
    for position, step in enumerate(steps):
        require(isinstance(step, Mapping), f"{code}:trial_index_step:{position}")
        if step.get("stimulus_family") != "chaser":
            continue
        index = step.get("step_index")
        chasers = (step.get("features") or {}).get("chasers") if isinstance(step.get("features"), Mapping) else None
        require(_is_int(index) and isinstance(chasers, list), f"{code}:trial_index_step:{position}")
        require(all(isinstance(chaser, Mapping) for chaser in chasers), f"{code}:trial_index_step:{position}")
        result[index] = chasers
    return result


def sealed_roles(trial_index: Mapping, code: str = "v7_chaser_role_differs_from_sealed") -> dict[int, list]:
    """step_index -> [features.chasers[i].role] for every chaser step."""

    return {
        step: [chaser.get("role") for chaser in chasers]
        for step, chasers in _chaser_steps(trial_index, code).items()
    }


# --- revision 8: binding -----------------------------------------------------------


def validate_semantic_v7_catalog(h5, binding: Mapping) -> str | None:
    """Semantic v7 only under sham_ring_v1, and sham_ring_v1 only with v7.

    A ``sham_ring_v1`` file without ``protocol_semantic_json`` is refused
    with this code, whatever other binding its table-version map might also
    match. Returns the file's semantic policy.
    """

    sham_ring = binding.get("catalog") == SHAM_RING_CATALOG
    if sham_ring:
        require(SEMANTIC_JSON in h5, "semantic_v7_catalog_mismatch:protocol_semantic_json_missing")
    policy = semantic_policy(h5)
    require((policy == SEMANTIC_V7) == sham_ring, f"semantic_v7_catalog_mismatch:{policy}")
    return policy


def validate_chaser_count_cap(h5, binding: Mapping) -> tuple[str, ...]:
    """``versions.chaser_count_cap`` with the enforcement the binding permits.

    Returns the admission flags it raises: empty, or
    ``(protocol_chaser_count_semantic_differs,)``.

    Under ``sham_ring_v1`` all three codes are enforced. Under older
    bindings the contract makes them an enforcement correction gated on a
    census or Jeremy's decision; Jeremy decided on 2026-12-01 to refuse more
    than 16 chasers, so ``protocol_chaser_count_exceeds_rendered_16`` is
    enforced on every binding. On 2026-12-05 he decided not to refuse older
    recordings for ``protocol_chaser_count_unknown``, so it is enforced only
    under ``sham_ring_v1``. On 2026-12-08 he decided on
    ``protocol_chaser_count_semantic_differs`` for older recordings: "don't
    refuse so long as its noted" (agent-contracts #155, merged ``8ae7f502``).
    Under older bindings a chaser step that fails the same test is admitted
    and the code is returned once, with no detail, however many steps fail. A missing
    semantic identity step list fails that test for every chaser step with a
    known count. A step whose count is unknown is not tested. A file without
    the semantic dataset raises no flag here; the protocol contract refuses it.
    """

    sham_ring = binding.get("catalog") == SHAM_RING_CATALOG
    if not sham_ring and TRIAL_INDEX_JSON not in h5:
        return ()
    trial_index = read_json(h5, TRIAL_INDEX_JSON)
    steps = trial_index.get("steps")
    if not isinstance(steps, list):
        require(not sham_ring, f"{COUNT_UNKNOWN}:steps")
        return ()
    semantic_steps = None
    if sham_ring:
        semantic_steps = _semantic_identity_steps(h5)
        require(isinstance(semantic_steps, list), f"{COUNT_SEMANTIC_DIFFERS}:identity_steps")
    differs = False
    for position, step in enumerate(steps):
        if not isinstance(step, Mapping) or step.get("stimulus_family") != "chaser":
            continue
        features = step.get("features")
        chasers = features.get("chasers") if isinstance(features, Mapping) else None
        if not isinstance(chasers, list):
            require(
                not sham_ring,
                f"{COUNT_UNKNOWN}:step={position}:index_status={step.get('index_status')!r}",
            )
            continue
        count = len(chasers)
        require(count <= MAX_RENDERED_CHASERS, f"{COUNT_EXCEEDS}:step={position}:chasers={count}")
        if not sham_ring:
            if differs or SEMANTIC_JSON not in h5:
                continue
            if semantic_steps is None:
                semantic_steps = _semantic_identity_steps(h5)
            differs = not _semantic_step_counts(semantic_steps, position, count)
            continue
        require(
            _semantic_step_counts(semantic_steps, position, count),
            f"{COUNT_SEMANTIC_DIFFERS}:step={position}",
        )
    return (COUNT_SEMANTIC_DIFFERS,) if differs else ()


def _semantic_identity_steps(h5) -> object:
    identity = read_json(h5, SEMANTIC_JSON).get("identity")
    return identity.get("steps") if isinstance(identity, Mapping) else None


def _semantic_step_counts(semantic_steps: object, position: int, count: int) -> bool:
    """The recorded semantic identity step names ``count`` chasers."""

    if not isinstance(semantic_steps, list) or position >= len(semantic_steps):
        return False
    semantic_step = semantic_steps[position]
    parameters = semantic_step.get("parameters") if isinstance(semantic_step, Mapping) else None
    recorded = parameters.get("chasers") if isinstance(parameters, Mapping) else None
    return (
        isinstance(parameters, Mapping)
        and parameters.get("type") == CHASER_PARAMS_TYPE
        and isinstance(recorded, list)
        and len(recorded) == count
    )


# --- revision 8: runtime rules -------------------------------------------------------


def validate_chaser_runtime(h5, policy: str | None) -> None:
    """``versions.semantic_v7_runtime`` for the file's semantic policy."""

    if policy == SEMANTIC_V7:
        _validate_v7(h5)
    else:
        _validate_before_v7(h5)


def _validate_before_v7(h5) -> None:
    """chaser_role_before_v7: no ``chaser_role`` key in parseable details."""

    if EVENTS in h5:
        for _, block in iter_blocks(h5[EVENTS]):
            for raw in block["details_json"]:
                details = _parse_object(raw)
                require(details is None or "chaser_role" not in details, "chaser_role_before_v7:event")
    if TRIALS in h5:
        for _, block in iter_blocks(h5[TRIALS]):
            for raw in block["details_json"]:
                details = _parse_object(raw)
                if details is None:
                    continue
                require("chaser_role" not in details, "chaser_role_before_v7:trial")
                for part in ("start", "end"):
                    value = details.get(part)
                    require(
                        not isinstance(value, dict) or "chaser_role" not in value,
                        f"chaser_role_before_v7:trial_{part}",
                    )


def _rows(h5, path: str, fields: tuple[str, ...]) -> list[dict]:
    rows = []
    if path not in h5:
        return rows
    for _, block in iter_blocks(h5[path]):
        for row in block:
            rows.append({name: row[name] for name in fields})
    return rows


def _validate_v7(h5) -> None:
    trial_index = read_json(h5, TRIAL_INDEX_JSON)
    roles = sealed_roles(trial_index, "v7_chaser_index_out_of_range")
    table = event_classes()
    enum = _enum(h5, EVENT_ENUM, "v7_chaser_event_unlisted")

    # Selected events (an enum name starting CHASER_, or a pinned id).
    events = []
    for row in _rows(h5, EVENTS, ("event_type_id", "event_name", "current_step_index", "details_json")):
        identifier = int(row["event_type_id"])
        enum_name = enum.get(identifier)
        if not ((enum_name or "").startswith("CHASER_") or identifier in table):
            continue
        entry = table.get(identifier)
        require(entry is not None, f"v7_chaser_event_unlisted:id={identifier}")
        name, kind = entry
        require(
            enum_name == name and _text(row["event_name"]) == name,
            f"v7_chaser_event_unlisted:names_differ:id={identifier}",
        )
        require(kind != "never_emitted", f"v7_chaser_event_unlisted:never_emitted:id={identifier}")
        events.append((identifier, kind, int(row["current_step_index"]), row["details_json"]))

    kinds = _enum(h5, TRIAL_KIND_ENUM, "v7_trial_row_details_mismatch")
    for identifier, name in CHASE_TRIAL_KINDS.items():
        require(kinds.get(identifier) == name, f"v7_trial_row_details_mismatch:trial_kind:{identifier}")
    reasons = _enum(h5, END_REASON_ENUM, "v7_trial_row_details_mismatch")
    require(
        reasons.get(SESSION_END_ID) == SESSION_END_NAME,
        "v7_trial_row_details_mismatch:end_reason_enum",
    )
    trials = _rows(h5, TRIALS, ("trial_id", "trial_kind_id", "step_index", "end_reason_id", "details_json"))

    # Details parse whole to one object.
    parsed_events = []
    for identifier, kind, step, raw in events:
        details = _parse_object(raw)
        require(details is not None, f"v7_chaser_details_unparseable:event:id={identifier}")
        parsed_events.append((identifier, kind, step, details))
    chase_rows, other_rows = [], []
    for row in trials:
        kind = int(row["trial_kind_id"])
        if kind in CHASE_TRIAL_KINDS:
            details = _parse_object(row["details_json"])
            require(details is not None, f"v7_chaser_details_unparseable:trial={int(row['trial_id'])}")
            chase_rows.append((row, details))
        else:
            other_rows.append(row)

    def keys_present(details: dict, where: str, *, schedule_planned: bool = False) -> None:
        index = details.get("chaser_index")
        require(_is_int(index), f"v7_chaser_keys_missing:{where}:chaser_index")
        if schedule_planned and index == -1:
            require("chaser_role" not in details, f"v7_chaser_keys_missing:{where}:role_with_index_-1")
            return
        role = details.get("chaser_role")
        require(type(role) is str and role in CHASER_ROLES, f"v7_chaser_keys_missing:{where}:chaser_role")

    for row, details in chase_rows:
        keys_present(details, f"trial={int(row['trial_id'])}")
    for identifier, kind, _step, details in parsed_events:
        if kind == "per_chaser":
            keys_present(details, f"event={identifier}", schedule_planned=identifier == SCHEDULE_PLANNED_ID)

    def sealed(step: int, details: dict, where: str) -> None:
        index = details["chaser_index"]
        step_roles = roles.get(step)
        require(
            step_roles is not None and 0 <= index < len(step_roles),
            f"v7_chaser_index_out_of_range:{where}:step={step}:chaser_index={index}",
        )

    def role_agrees(step: int, details: dict, where: str) -> None:
        index = details["chaser_index"]
        require(
            _same(details["chaser_role"], roles[step][index]),
            f"v7_chaser_role_differs_from_sealed:{where}",
        )

    per_chaser = [
        (identifier, step, details)
        for identifier, kind, step, details in parsed_events
        if kind == "per_chaser"
        and not (identifier == SCHEDULE_PLANNED_ID and details["chaser_index"] == -1)
    ]
    for row, details in chase_rows:
        sealed(int(row["step_index"]), details, f"trial={int(row['trial_id'])}")
    for identifier, step, details in per_chaser:
        sealed(step, details, f"event={identifier}")
    for row, details in chase_rows:
        role_agrees(int(row["step_index"]), details, f"trial={int(row['trial_id'])}")
    for identifier, step, details in per_chaser:
        role_agrees(step, details, f"event={identifier}")

    for identifier, kind, _step, details in parsed_events:
        if kind == "step_level":
            require(
                not any(key in details for key in CHASER_KEYS),
                f"v7_step_level_event_has_chaser_keys:id={identifier}",
            )

    for row, details in chase_rows:
        _check_chase_row(row, details)
    for row in other_rows:
        details = _parse_object(row["details_json"])
        if details is None:
            continue
        where = f"v7_trial_row_details_mismatch:non_chase_trial={int(row['trial_id'])}"
        require(not any(key in details for key in CHASER_KEYS), where)
        for part in ("start", "end"):
            value = details.get(part)
            require(not isinstance(value, dict) or not any(key in value for key in CHASER_KEYS), where)

    planned = _validate_planned_group(h5, trial_index, roles)
    for identifier, _kind, step, details in parsed_events:
        if identifier == SCHEDULE_PLANNED_ID:
            _check_schedule_planned(details, step, planned)


def _check_chase_row(row, details: dict) -> None:
    where = f"v7_trial_row_details_mismatch:trial={int(row['trial_id'])}"
    start, end = details.get("start"), details.get("end")
    require(type(start) is dict and type(end) is dict, where + ":start_end_objects")
    for key in CHASER_KEYS:
        require(key in start and _same(start[key], details[key]), f"{where}:start_{key}")
    require(end != {}, where + ":end_empty")
    reason = end.get("reason")
    if int(row["end_reason_id"]) == SESSION_END_ID:
        if end == {"reason": SESSION_END_NAME} and type(end["reason"]) is str:
            return
        require(
            _same(reason, "SESSION_ENDED")
            and all(key in end and _same(end[key], details[key]) for key in CHASER_KEYS),
            where + ":session_end",
        )
        return
    require(
        not (isinstance(reason, str) and reason in SESSION_END_REASONS),
        where + ":session_end_reason_not_7",
    )
    for key in CHASER_KEYS:
        require(key in end and _same(end[key], details[key]), f"{where}:end_{key}")


def _scalar_int32(attrs, name: str, where: str) -> int:
    require(name in attrs, f"{where}:{name}")
    raw = attrs.get_id(name)
    require(
        raw.shape == () and raw.dtype == np.dtype("<i4"),
        f"{where}:{name}_type",
    )
    return int(attrs[name])


def _float64_vector(group, name: str, length: int, where: str) -> np.ndarray:
    dataset = group.get(name)
    require(isinstance(dataset, h5py.Dataset), f"{where}:{name}")
    require(
        dataset.dtype == np.dtype("<f8") and dataset.shape == (length,),
        f"{where}:{name}_layout",
    )
    return dataset[()] if length else np.zeros(0, dtype="<f8")


def _validate_planned_group(h5, trial_index: Mapping, roles: dict[int, list]) -> dict[int, dict]:
    """v7_planned_group_invalid; returns step -> the group's checked values."""

    code = "v7_planned_group_invalid"
    steps = trial_index.get("steps")
    require(isinstance(steps, list), f"{code}:trial_index_steps")
    if not roles:
        require(PLANNED not in h5 or len(h5[PLANNED]) == 0, f"{code}:group_without_chaser_step")
        return {}
    group = h5.get(PLANNED)
    require(isinstance(group, h5py.Group), f"{code}:missing:{PLANNED}")
    expected = {f"step_{step}" for step in roles}
    for name in group:
        require(STEP_NAME.match(name) is not None and name in expected, f"{code}:unexpected:{name}")
    result = {}
    for step, step_roles in roles.items():
        name = f"step_{step}"
        where = f"{code}:{name}"
        member = group.get(name)
        require(isinstance(member, h5py.Group), where + ":missing")
        n_chases = _scalar_int32(member.attrs, "n_chases", where)
        require(n_chases >= 0, where + ":n_chases_negative")
        training = _float64_vector(member, "planned_onsets_s_training", n_chases, where)
        _float64_vector(member, "planned_onsets_s_step", n_chases, where)
        require(
            bool(np.all(np.diff(training) > 0)),
            where + ":planned_onsets_s_training_not_ascending",
        )
        _float64_vector(member, "cooldown_s_by_chaser", len(step_roles), where)
        active = _scalar_int32(member.attrs, "active_chaser_index", where)
        if n_chases == 0:
            require(active == -1, where + ":active_chaser_index")
        else:
            require(0 <= active < len(step_roles), where + ":active_chaser_index")
        result[step] = {"n_chases": n_chases, "active": active, "training": training}
    return result


def _check_schedule_planned(details: dict, step: int, planned: dict[int, dict]) -> None:
    code = f"v7_schedule_planned_mismatch:step={step}"
    index = details["chaser_index"]
    expected = SCHEDULE_PLANNED_KEYS | ({"chaser_role"} if index >= 0 else set())
    require(set(details) == expected, code + ":keys")
    require(_same(details["planned_group_parent"], PLANNED), code + ":planned_group_parent")
    group = planned.get(step)
    require(group is not None, code + ":step_group_missing")
    n_chases = details["n_chases"]
    require(_is_int(n_chases) and n_chases == group["n_chases"], code + ":n_chases")
    require(index == group["active"], code + ":chaser_index")
    mode = details["schedule_mode"]
    require(type(mode) is str, code + ":schedule_mode")
    require(
        (index == -1) == (n_chases == 0) == (mode != FIXED_SCHEDULE_MODE),
        code + ":schedule_equivalence",
    )
    onsets = details["planned_onsets_s_training"]
    require(isinstance(onsets, list) and len(onsets) == len(group["training"]), code + ":onsets_length")
    for value, stored in zip(onsets, group["training"]):
        require(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
            and np.float64(float(value)).view(np.uint64) == np.float64(stored).view(np.uint64),
            code + ":onsets",
        )
    seed = details["effective_wander_rng_seed"]
    require(_is_int(seed) and seed >= 0, code + ":effective_wander_rng_seed")


__all__ = [
    "COUNT_EXCEEDS",
    "COUNT_SEMANTIC_DIFFERS",
    "COUNT_UNKNOWN",
    "SEMANTIC_V7",
    "SHAM_RING_CATALOG",
    "event_classes",
    "sealed_roles",
    "semantic_policy",
    "validate_chaser_count_cap",
    "validate_chaser_runtime",
    "validate_semantic_v7_catalog",
]
