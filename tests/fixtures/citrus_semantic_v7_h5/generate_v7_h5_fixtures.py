#!/usr/bin/env python3
"""Semantic v7 H5-level fixtures (agent-contracts unified H5 admission
revision 8; docs/chaser_role_v7_moving_sham.md).

Input: the admitted H5 the GPU harness writes (tests/gpu_harness,
v7_admitted_recording_fixture, CITRUS_V7_H5_FIXTURE_OUT): one CHASER step,
a fixed-schedule test chaser (index 0) and a moving sham (index 1) in the
background code. It is synthetic and fish-free; never staged.

  check:  generate_v7_h5_fixtures.py check ADMITTED.h5
          Citrus's own reading of the v7 rules on the admitted file (exit 1 on
          any violation), so a writer regression shows here first.
  derive: generate_v7_h5_fixtures.py derive ADMITTED.h5 OUT_DIR
          writes one refused copy per mutation below (h5py edits of the
          admitted bytes; nothing else changes) and OUT_DIR/manifest.json with
          every file's sha256 and the rule it breaks.

  check-variants: generate_v7_h5_fixtures.py check-variants VARIANT_DIR OUT_DIR
          the ADMITTED variants the harness case v7_admitted_variant_fixtures
          writes (<out>/admitted_variants/<name>.h5): check() must find no
          error in each, and each must show the path it exists for (VARIANTS
          below). Copies them gzip -n to OUT_DIR with manifest.json.

  derive-v6: generate_v7_h5_fixtures.py derive-v6 PILOT.h5 SHA256 OUT_DIR
          the v6 case: checks the real v6 recording's sha256 first, then
          writes one copy with chaser_role added to one per-chaser event and
          one chase trial row (refused: v6 has no role keys). Real fish data:
          for the contract test only, never staged, never vendored.
"""

import hashlib
import json
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np

EVENTS = "/events/records"
TRIALS = "/trials/trial_index"
PLANNED = "/protocol/planned/chaser/planned"
OVERLAY_SETTINGS = "/components/video_tracking_overlay/settings_json"
OVERLAY_STATES = "/components/video_tracking_overlay/states"
CHASER_STATES = "/components/chaser/states"

# Semantic v7 event classes (src/stimuli/chaser_event_classes.h), by id.
PER_CHASER = {27, 28, 33, 34, 35, 36, 39, 40, 43, 44, 45, 48, 55, 105, 106, 107, 108,
              109, 110, 111, 112, 113, 114, 115, 116, 117, 118}
STEP_LEVEL = {24, 25, 26, 29, 30, 31, 32, 87, 88, 103, 104}
NEVER_EMITTED = {37, 38, 41, 42, 46, 47}
SESSION_END = 7


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return "sha256:" + h.hexdigest()


def roles_from_protocol(f):
    """Sealed roles per step: protocol_trial_index_json features.chasers[].role."""
    ti = json.loads(f["/protocol/authored/protocol_trial_index_json"][()].decode())
    roles = {}
    for step in ti["steps"]:
        chasers = (step.get("features") or {}).get("chasers") or []
        roles[step["step_index"]] = [c.get("role") for c in chasers]
    return roles


def details(raw):
    return json.loads(raw.decode())


def check(path):
    errors = []
    with h5py.File(path, "r") as f:
        roles = roles_from_protocol(f)
        events = f[EVENTS][()]
        for r in events:
            eid = int(r["event_type_id"])
            name = r["event_name"].decode()
            if not name.startswith("CHASER"):
                continue
            try:
                d = details(r["details_json"])
            except ValueError:
                errors.append(f"{name}: details_json does not parse")
                continue
            step_roles = roles.get(int(r["current_step_index"]), [])
            if eid in NEVER_EMITTED:
                errors.append(f"{name} ({eid}) is never emitted")
            elif eid in STEP_LEVEL:
                if "chaser_index" in d or "chaser_role" in d:
                    errors.append(f"step-level {name} carries a role key")
            elif eid in PER_CHASER:
                i = d.get("chaser_index")
                if eid == 114 and i == -1:
                    if "chaser_role" in d:
                        errors.append("SCHEDULE_PLANNED with chaser_index -1 carries a role")
                    continue
                if not isinstance(i, int) or not 0 <= i < len(step_roles):
                    errors.append(f"{name}: chaser_index {i} out of range")
                elif d.get("chaser_role") != step_roles[i]:
                    errors.append(f"{name}: chaser_role {d.get('chaser_role')} != sealed {step_roles[i]}")
            else:
                errors.append(f"{name} ({eid}) is not in the v7 table")
            if eid == 114:
                g = PLANNED + "/step_" + str(int(r["current_step_index"]))
                if g not in f:
                    errors.append(f"no {g}")
                    continue
                grp = f[g]
                if int(grp.attrs["n_chases"]) != d["n_chases"]:
                    errors.append("planned n_chases differs from SCHEDULE_PLANNED")
                if int(grp.attrs["active_chaser_index"]) != d["chaser_index"]:
                    errors.append("planned active_chaser_index differs from SCHEDULE_PLANNED")
                if list(grp["planned_onsets_s_training"][()]) != d["planned_onsets_s_training"]:
                    errors.append("planned onsets differ from SCHEDULE_PLANNED")
                if d.get("planned_group_parent") != PLANNED:
                    errors.append("planned_group_parent is not " + PLANNED)
        for step, step_roles in roles.items():
            if step_roles and PLANNED + "/step_" + str(step) not in f:
                errors.append(f"CHASER step {step} has no planned group")
        for t in f[TRIALS][()]:
            if int(t["trial_kind_id"]) not in (1, 2):
                continue
            d = details(t["details_json"])
            step_roles = roles.get(int(t["step_index"]), [])
            start, end = d.get("start", {}), d.get("end", {})
            for key in ("chaser_index", "chaser_role"):
                if key not in d:
                    errors.append(f"trial {int(t['trial_id'])}: no top-level {key}")
                elif d[key] != start.get(key):
                    errors.append(f"trial {int(t['trial_id'])}: {key} differs from start")
            i = d.get("chaser_index")
            if isinstance(i, int) and 0 <= i < len(step_roles) and d.get("chaser_role") != step_roles[i]:
                errors.append(f"trial {int(t['trial_id'])}: role differs from sealed")
            if int(t["end_reason_id"]) == SESSION_END:
                # Two writers end a row with SESSION_END (Jeremy, 2026-12-04):
                # the logger closing a still-open trial writes exactly
                # {"reason": "SESSION_END"}; Arena::Stop ending a running chase
                # or episode writes the chaser's end object, reason
                # "SESSION_ENDED", with the row's chaser_index and chaser_role.
                manager_stop = (end.get("reason") == "SESSION_ENDED" and
                                all(end.get(k) == d.get(k) for k in ("chaser_index", "chaser_role")))
                if end != {"reason": "SESSION_END"} and not manager_stop:
                    errors.append(f"trial {int(t['trial_id'])}: SESSION_END row end is neither "
                                  "{reason: SESSION_END} nor a SESSION_ENDED end of the row's chaser")
            else:
                if end.get("reason") in ("SESSION_END", "SESSION_ENDED"):
                    # arena.cpp maps both strings to 7, so only 7 may carry them.
                    errors.append(f"trial {int(t['trial_id'])}: end reason {end.get('reason')} "
                                  f"on a row whose end_reason_id is {int(t['end_reason_id'])}, not 7")
                for key in ("chaser_index", "chaser_role"):
                    if end.get(key) != d.get(key):
                        errors.append(f"trial {int(t['trial_id'])}: end {key} differs")
        errors.extend(check_overlay(f, roles))
    return errors


def check_overlay(f, roles):
    """Settings v2 constants and states v2 sham_ring_mask (CHASER steps with one role list)."""
    errors = []
    if OVERLAY_SETTINGS not in f:
        return errors
    settings = json.loads(f[OVERLAY_SETTINGS][()].decode())
    if settings.get("schema_version") != 2:
        errors.append("overlay settings are not v2")
    if settings.get("video_px_per_canvas_px") != 1:
        errors.append("overlay video_px_per_canvas_px is not 1")
    outline = settings.get("sham_outline")
    if outline != {"color_rgba8": [0, 0, 0, 255], "width_px": 2,
                   "radius_rule": "chaser_state_chaser_radius_px_outer_edge_v1",
                   "drawn_when": "sham_chaser_state_row_present_v1"}:
        errors.append("overlay settings v2 sham_outline missing or not the v7 constants")
    chaser_roles = [r for r in roles.values() if r]
    step_roles = chaser_roles[0] if chaser_roles else []
    if any(r != step_roles for r in chaser_roles):
        # The mask check maps rows to roles without a frame -> step map.
        errors.append("overlay check: CHASER steps with different roles are not supported")
        return errors
    shams = {i for i, r in enumerate(step_roles) if r == "sham"}
    expected = {}
    for row in f[CHASER_STATES][()]:
        i = int(row["chaser_index"])
        frame = int(row["stimulus_frame_num"])
        expected.setdefault(frame, 0)
        if i in shams:
            expected[frame] |= 1 << i
    for row in f[OVERLAY_STATES][()]:
        mask = int(row["sham_ring_mask"])
        frame = int(row["stimulus_frame_num"])
        if mask >> 16:
            errors.append(f"frame {frame}: sham_ring_mask bit >= 16 set")
        if mask & ~sum(1 << i for i in shams) & 0xFFFF:
            errors.append(f"frame {frame}: sham_ring_mask sets a test chaser's bit")
        if mask != expected.get(frame, 0):
            errors.append(f"frame {frame}: sham_ring_mask {mask} != {expected.get(frame, 0)} from the chaser rows")
        if len(errors) > 20:
            break
    return errors


def edit_overlay_mask(change):
    def apply(f):
        data = f[OVERLAY_STATES][()]
        for k, row in enumerate(data):
            if int(row["sham_ring_mask"]) != 0:
                data[k]["sham_ring_mask"] = change(int(row["sham_ring_mask"]))
                f[OVERLAY_STATES][k] = data[k]
                return
        raise SystemExit("no overlay row with a sham bit")
    return apply


def edit_overlay_settings(change):
    def apply(f):
        settings = json.loads(f[OVERLAY_SETTINGS][()].decode())
        change(settings)
        dtype = f[OVERLAY_SETTINGS].dtype
        del f[OVERLAY_SETTINGS]
        f.create_dataset(OVERLAY_SETTINGS, data=json.dumps(settings), dtype=dtype)
    return apply


def edit_event(f, pick, change):
    data = f[EVENTS][()]
    for k, r in enumerate(data):
        if pick(r):
            change(data, k)
            f[EVENTS][k] = data[k]
            return
    raise SystemExit("no event matched the mutation")


def set_event_details(data, k, d):
    data[k]["details_json"] = json.dumps(d, separators=(",", ":")).encode()


def by_id(eid):
    return lambda r: int(r["event_type_id"]) == eid


def mutate_event(eid, fn):
    def apply(f):
        def change(data, k):
            d = details(data[k]["details_json"])
            fn(d)
            set_event_details(data, k, d)
        edit_event(f, by_id(eid), change)
    return apply


def mutate_trial(fn, end_reason=None):
    def apply(f):
        data = f[TRIALS][()]
        for k, t in enumerate(data):
            if int(t["trial_kind_id"]) in (1, 2):
                d = details(t["details_json"])
                fn(d)
                data[k]["details_json"] = json.dumps(d, separators=(",", ":")).encode()
                if end_reason is not None:
                    data[k]["end_reason_id"] = end_reason
                f[TRIALS][k] = data[k]
                return
        raise SystemExit("no chase trial row")
    return apply


def drop(key):
    return lambda d: d.pop(key)


def setv(key, value):
    return lambda d: d.__setitem__(key, value)


def rename_to_never_emitted(f):
    def change(data, k):
        data[k]["event_type_id"] = 37
        data[k]["event_name"] = b"CHASER_LOOM_MAX_SIZE"
    edit_event(f, by_id(35), change)


def truncate_event(f):
    def change(data, k):
        raw = data[k]["details_json"]
        data[k]["details_json"] = raw[: len(raw) // 2]
    edit_event(f, by_id(27), change)


def planned_attr(name, value):
    def apply(f):
        f[PLANNED + "/step_0"].attrs.modify(name, np.int32(value))
    return apply


def planned_onset_shift(f):
    ds = f[PLANNED + "/step_0/planned_onsets_s_training"]
    v = ds[()]
    v[0] += 0.001
    ds[...] = v


def drop_planned_group(f):
    del f[PLANNED + "/step_0"]


def end_reason_session_with_extra(d):
    d["end"] = {"reason": "SESSION_END", "chaser_index": 0}


def end_reason_session_ended_on_completed(d):
    # The chaser's own end object, reason SESSION_ENDED, left on a row whose
    # end_reason_id is 1 (DURATION_COMPLETED).
    d["end"] = dict(d["end"], reason="SESSION_ENDED")


def end_reason_session_ended_wrong_role(d):
    # Arena::Stop's shape (reason SESSION_ENDED, the chaser's end object) but
    # naming the sham's role on the test chaser's row.
    end = dict(d["end"])
    end["reason"] = "SESSION_ENDED"
    end["completed"] = False
    end["chaser_role"] = "sham"
    d["end"] = end


MUTATIONS = [
    ("refused_trial_missing_chaser_role", "a chase row without top-level chaser_role", mutate_trial(drop("chaser_role"))),
    ("refused_trial_role_disagrees_with_sealed", "top-level chaser_role sham on the test chaser's row", mutate_trial(setv("chaser_role", "sham"))),
    ("refused_trial_end_role_disagrees", "end.chaser_role differs from the row's", mutate_trial(lambda d: d["end"].__setitem__("chaser_role", "sham"))),
    ("refused_trial_end_empty_non_stop", "end {} on a DURATION_COMPLETED (1) row", mutate_trial(setv("end", {}), end_reason=1)),
    ("refused_trial_session_end_inexact", "end_reason 7 with end {\"reason\":\"SESSION_END\"} plus an extra key (neither SESSION_END form)", mutate_trial(end_reason_session_with_extra, end_reason=SESSION_END)),
    ("refused_trial_session_ended_reason_not_7", "end reason SESSION_ENDED on an end_reason 1 (DURATION_COMPLETED) row", mutate_trial(end_reason_session_ended_on_completed, end_reason=1)),
    ("refused_trial_session_ended_role_disagrees", "end_reason 7, end reason SESSION_ENDED naming chaser_role sham on the test chaser's row", mutate_trial(end_reason_session_ended_wrong_role, end_reason=SESSION_END)),
    ("refused_event_missing_chaser_role", "CHASER_CHASE_SEQUENCE_START without chaser_role", mutate_event(27, drop("chaser_role"))),
    ("refused_event_role_disagrees_with_sealed", "CHASER_APPROACHING with chaser_role sham for the test chaser", mutate_event(35, setv("chaser_role", "sham"))),
    ("refused_event_chaser_index_out_of_range", "CHASER_APPROACHING with chaser_index 2 in a 2-chaser step", mutate_event(35, setv("chaser_index", 2))),
    ("refused_step_level_event_with_role_keys", "CHASER_TRAINING_START carrying chaser_index and chaser_role",
     mutate_event(25, lambda d: d.update({"chaser_index": 0, "chaser_role": "test"}))),
    ("refused_never_emitted_event_id", "CHASER_APPROACHING relabelled as never-emitted 37 CHASER_LOOM_MAX_SIZE", rename_to_never_emitted),
    ("refused_truncated_event_details", "CHASER_CHASE_SEQUENCE_START details_json cut in half", truncate_event),
    ("refused_planned_n_chases_mismatch", "step_0 n_chases 2 vs the event's 1", planned_attr("n_chases", 2)),
    ("refused_planned_active_chaser_mismatch", "step_0 active_chaser_index 1 vs the event's 0", planned_attr("active_chaser_index", 1)),
    ("refused_planned_onset_mismatch", "step_0 planned_onsets_s_training[0] + 1 ms", planned_onset_shift),
    ("refused_chaser_step_without_planned_group", "step_0 deleted", drop_planned_group),
    ("refused_mask_test_chaser_bit", "sham_ring_mask with the test chaser's bit 0 set", edit_overlay_mask(lambda m: m | 1)),
    ("refused_mask_bit_16_or_higher", "sham_ring_mask with bit 16 set", edit_overlay_mask(lambda m: m | (1 << 16))),
    ("refused_mask_missing_sham_bit", "sham_ring_mask 0 on a frame with a sham chaser row", edit_overlay_mask(lambda m: 0)),
    ("refused_overlay_settings_without_sham_outline", "settings v2 without sham_outline",
     edit_overlay_settings(lambda d: d.pop("sham_outline"))),
    ("refused_overlay_video_px_per_canvas_px_2", "settings v2 with video_px_per_canvas_px 2",
     edit_overlay_settings(lambda d: d.__setitem__("video_px_per_canvas_px", 2))),
]


def derive(admitted, out_dir):
    out_dir.mkdir(parents=True, exist_ok=False)
    errs = check(admitted)
    if errs:
        raise SystemExit("the admitted file fails Citrus's own check: " + "; ".join(errs))
    target = out_dir / "admitted_v7_test_and_moving_sham.h5"
    shutil.copyfile(admitted, target)
    files = [{"file": target.name, "expected": "admitted", "sha256": sha256(target)}]
    for name, description, apply in MUTATIONS:
        path = out_dir / (name + ".h5")
        shutil.copyfile(admitted, path)
        with h5py.File(path, "r+") as f:
            apply(f)
        found = check(path)
        if not found:
            raise SystemExit(f"{name}: Citrus's check does not refuse the mutation")
        files.append({"file": path.name, "expected": "refused", "mutation": description,
                      "citrus_check_errors": found, "sha256": sha256(path)})
    manifest = {
        "schema_id": "citrus.semantic_v7_h5_fixtures", "schema_version": 1,
        "generator": "tools/generate_v7_h5_fixtures.py",
        "admitted_source": "tests/gpu_harness v7_admitted_recording_fixture (synthetic, fish-free, never staged)",
        "admitted_source_sha256": sha256(admitted),
        "v6_case": "derive-v6 from a real v6 pilot recording (sha256 checked; not vendored)",
        "files": files,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"files": len(files)}))


def derive_v6(pilot, expected_sha, out_dir):
    if sha256(pilot) != expected_sha:
        raise SystemExit(f"{pilot}: sha256 is not {expected_sha}")
    out_dir.mkdir(parents=True, exist_ok=False)
    target = out_dir / "refused_v6_with_chaser_role.h5"
    shutil.copyfile(pilot, target)
    with h5py.File(target, "r+") as f:
        policy = json.loads(f["/protocol/authored/protocol_semantic_json"][()].decode())["normalization_policy"]
        if policy != "citrus.protocol.semantic.v6":
            raise SystemExit(f"{pilot} is {policy}, not v6")
        mutate_event(27, setv("chaser_role", "test"))(f)
        mutate_trial(setv("chaser_role", "test"))(f)
    manifest = {"schema_id": "citrus.semantic_v7_h5_fixtures.v6_case", "schema_version": 1,
                "generator": "tools/generate_v7_h5_fixtures.py derive-v6",
                "source_sha256": expected_sha, "source_policy": "citrus.protocol.semantic.v6",
                "expected_admitted_untouched": True,
                "files": [{"file": target.name, "expected": "refused",
                           "mutation": "chaser_role added to the first CHASER_CHASE_SEQUENCE_START and the first chase trial row",
                           "sha256": sha256(target)}]}
    (out_dir / "manifest_v6.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"files": 1}))


def _events(f):
    out = []
    for r in f[EVENTS][()]:
        out.append((int(r["event_type_id"]), int(r["current_step_index"]), details(r["details_json"])
                    if r["event_name"].decode().startswith("CHASER") else {}))
    return out


def _trials(f):
    return [(int(t["trial_kind_id"]), int(t["end_reason_id"]), details(t["details_json"]))
            for t in f[TRIALS][()]]


def _sham_chases(f):
    return any(k == 1 and d.get("chaser_role") == "sham" for k, _, d in _trials(f))


def _session_end_chase(f):
    return any(k == 1 and e == SESSION_END for k, e, d in _trials(f))


def _behavior_episode(f):
    return any(k == 2 for k, _, _ in _trials(f))


def _non_fixed_schedule(f):
    planned = [d for eid, _, d in _events(f) if eid == 114]
    grp = f.get(PLANNED + "/step_0")
    return (len(planned) == 1 and planned[0].get("chaser_index") == -1 and
            planned[0].get("n_chases") == 0 and planned[0].get("planned_onsets_s_training") == [] and
            grp is not None and len(grp["planned_onsets_s_training"][()]) == 0)


def _two_chaser_steps(f):
    steps = sorted({s for eid, s, _ in _events(f) if eid == 114})
    return len(steps) == 2 and steps[0] == 0 and all(PLANNED + "/step_" + str(s) in f for s in steps)


VARIANTS = {
    "admitted_v7_sham_chasing": ("a kind-1 chase row with chaser_role sham", _sham_chases),
    "admitted_v7_chase_ended_by_session_end": (
        "a kind-1 chase row ended by SESSION_END (Arena::Stop: end reason SESSION_ENDED)",
        _session_end_chase),
    "admitted_v7_behavior_episode": ("a kind-2 CHASER_BEHAVIOR_EPISODE row", _behavior_episode),
    "admitted_v7_bernoulli_schedule": (
        "SCHEDULE_PLANNED with chaser_index -1, n_chases 0 and empty onsets", _non_fixed_schedule),
    "admitted_v7_two_chaser_steps": ("two CHASER steps with planned groups step_0 and step_k",
                                     _two_chaser_steps),
}


def check_variants(variant_dir, out_dir):
    import gzip
    out_dir.mkdir(parents=True, exist_ok=True)
    files, failed = [], []
    for name, (shows, has_path) in VARIANTS.items():
        src = variant_dir / (name + ".h5")
        if not src.exists():
            failed.append(f"{name}: missing")
            continue
        errs = check(src)
        with h5py.File(src, "r") as f:
            if not has_path(f):
                errs.append("does not show " + shows)
        if errs:
            failed.append(f"{name}: {errs[:5]}")
            continue
        gz = out_dir / (name + ".h5.gz")
        with open(src, "rb") as raw, open(gz, "wb") as dst:
            with gzip.GzipFile(filename="", mode="wb", fileobj=dst, mtime=0) as z:
                shutil.copyfileobj(raw, z)
        files.append({"file": name + ".h5", "expected": "admitted", "exercises": shows,
                      "sha256": sha256(src), "gz_sha256": sha256(gz)})
    if failed:
        sys.exit("\n".join(failed))
    manifest = {"schema_id": "citrus.semantic_v7_h5_admitted_variants", "schema_version": 1,
                "generator": "tools/generate_v7_h5_fixtures.py check-variants",
                "source": "citrus_gpu_tests v7_admitted_variant_fixtures (synthetic 120 Hz rig, fish-free)",
                "files": files}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"files": len(files)}))


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "check":
        errs = check(Path(sys.argv[2]))
        print(json.dumps({"errors": errs}, indent=2))
        sys.exit(1 if errs else 0)
    if len(sys.argv) == 4 and sys.argv[1] == "derive":
        derive(Path(sys.argv[2]), Path(sys.argv[3]))
        return
    if len(sys.argv) == 4 and sys.argv[1] == "check-variants":
        check_variants(Path(sys.argv[2]), Path(sys.argv[3]))
        return
    if len(sys.argv) == 5 and sys.argv[1] == "derive-v6":
        derive_v6(Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]))
        return
    sys.exit(__doc__)


if __name__ == "__main__":
    main()
