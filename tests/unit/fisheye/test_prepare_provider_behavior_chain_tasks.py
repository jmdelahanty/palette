"""Sealed task files for one provider-behaviour campaign."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fisheye.utils import materialize_provider_behavior_chain as chain
from fisheye.utils import prepare_provider_behavior_chain_tasks as mod

RECORDINGS = ["2026-08-10T17-20-55Z_arena_1_demo", "2026-08-10T17-20-55Z_arena_2_demo"]
POSITION_SHA = "a" * 64


def _spec(tmp_path: Path, **changes: object) -> dict[str, object]:
    root = tmp_path / "recordings"
    for recording in RECORDINGS:
        (root / recording / "zarr" / f"{recording}_analysis.zarr").mkdir(parents=True)
    raw: dict[str, object] = {
        "schema": mod.SPEC_SCHEMA,
        "campaign_id": "demo_campaign_v1",
        "recordings_root": str(root),
        "recordings": list(RECORDINGS),
        "source_runs": {
            "position": "position_bbox_v2",
            "body_frame": "body_frame_v1",
            "stimulus": "stimulus_v2",
        },
        "protocol_semantic_selection_run": "semantic_v2",
        "output_runs": {
            "tracking": "tracking_v1",
            "motion": "motion_v1",
            "swim_bouts": "bouts_v1",
            "stimulus_epochs_v1": "epochs_v1",
            "stimulus_epochs_v2": "epochs_v2",
            "epoch_summary": "summary_v1",
        },
    }
    raw.update(changes)
    return raw


def _facts(archive: Path, position_run_path: str) -> tuple[str, float]:
    assert position_run_path == mod.POSITION_PREFIX + "position_bbox_v2"
    return POSITION_SHA, 100.0


def test_build_tasks_seals_one_v4_task_per_recording(tmp_path: Path) -> None:
    spec = mod.parse_spec(_spec(tmp_path))
    tasks = mod.build_tasks(spec, recording_facts=_facts)

    assert list(tasks) == RECORDINGS
    for recording, task in tasks.items():
        assert task["schema_version"] == chain.RECEIPTED_TASK_SCHEMA_VERSION
        assert task["recording_id"] == recording
        assert task["fps"] == 100.0 and task["arena_id"] == 0
        assert task["source_runs"]["position"] == {
            "run_path": mod.POSITION_PREFIX + "position_bbox_v2",
            "manifest_sha256": POSITION_SHA,
        }
        assert task["output_runs"]["swim_bouts"] == "bouts_v1"
        assert task["metric_disposition"] == chain.LINEAR_ONLY_DISPOSITION
        # The chain's own loader accepts the sealed task unchanged.
        assert chain.load_task(task)["task_sha256"] == task["task_sha256"]


def test_naming_the_row_rule_seals_v5_tasks_and_omitting_it_keeps_v4(
    tmp_path: Path,
) -> None:
    rule = "position_restricted_to_body_frame_rows.v1"
    raw = _spec(tmp_path)
    plain = mod.build_tasks(mod.parse_spec(raw), recording_facts=_facts)
    named = mod.build_tasks(
        mod.parse_spec({**raw, "position_body_frame_profile": rule}),
        recording_facts=_facts,
    )
    for recording in RECORDINGS:
        assert plain[recording]["schema_version"] == chain.RECEIPTED_TASK_SCHEMA_VERSION
        assert "position_body_frame_profile" not in plain[recording]
        assert named[recording]["schema_version"] == chain.ROW_RULE_TASK_SCHEMA_VERSION
        assert named[recording]["position_body_frame_profile"] == rule
        assert named[recording]["task_sha256"] != plain[recording]["task_sha256"]
        assert chain.load_task(named[recording]) == named[recording]


def test_written_task_files_load_through_the_chain_and_rewrites_are_idempotent(
    tmp_path: Path,
) -> None:
    tasks = mod.build_tasks(mod.parse_spec(_spec(tmp_path)), recording_facts=_facts)
    tasks_dir = tmp_path / "tasks"

    assert set(mod.write_tasks(tasks, tasks_dir).values()) == {"written"}
    for recording in RECORDINGS:
        loaded = chain.load_task(tasks_dir / f"{recording}.json")
        assert loaded["task_sha256"] == tasks[recording]["task_sha256"]
    assert set(mod.write_tasks(tasks, tasks_dir).values()) == {"unchanged"}
    assert sorted(path.name for path in tasks_dir.iterdir()) == sorted(
        f"{recording}.json" for recording in RECORDINGS
    )


def test_a_different_existing_task_is_refused_and_nothing_is_written(tmp_path: Path) -> None:
    tasks = mod.build_tasks(mod.parse_spec(_spec(tmp_path)), recording_facts=_facts)
    tasks_dir = tmp_path / "tasks"
    tasks_dir.mkdir()
    (tasks_dir / f"{RECORDINGS[1]}.json").write_text("{}\n")

    with pytest.raises(mod.CampaignSpecError, match="already holds a different task"):
        mod.write_tasks(tasks, tasks_dir)
    assert not (tasks_dir / f"{RECORDINGS[0]}.json").exists()


def test_one_unusable_recording_fails_the_whole_campaign(tmp_path: Path) -> None:
    spec = mod.parse_spec(_spec(tmp_path))

    def facts(archive: Path, position_run_path: str) -> tuple[str, float]:
        if RECORDINGS[1] in str(archive):
            raise ValueError("position run is not complete")
        return POSITION_SHA, 100.0

    with pytest.raises(mod.CampaignSpecError, match="1 of 2 recording") as error:
        mod.build_tasks(spec, recording_facts=facts)
    assert RECORDINGS[1] in str(error.value) and "not complete" in str(error.value)


def test_a_missing_analysis_zarr_is_reported(tmp_path: Path) -> None:
    raw = _spec(tmp_path)
    raw["recordings"] = [*RECORDINGS, "2026-08-10T17-20-55Z_arena_3_demo"]
    with pytest.raises(mod.CampaignSpecError, match="no analysis Zarr"):
        mod.build_tasks(mod.parse_spec(raw), recording_facts=_facts)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"schema": "other"}, "spec schema must be"),
        ({"recordings": []}, "non-empty list"),
        ({"recordings": [RECORDINGS[0], RECORDINGS[0]]}, "twice"),
        ({"recordings_root": "relative/path"}, "absolute path"),
        ({"arena_id": True}, "arena_id"),
        ({"extra": 1}, "unknown spec field"),
        ({"position_body_frame_profile": "drop_some_rows"}, "position_body_frame_profile"),
        ({"protocol_semantic_selection_run": "latest"}, "not the selector"),
        (
            {"source_runs": {"position": "latest", "body_frame": "b", "stimulus": "s"}},
            "not the selector",
        ),
        ({"source_runs": {"position": "p", "body_frame": "b"}}, "must contain exactly"),
        (
            {
                "output_runs": {
                    "tracking": "t",
                    "motion": "m",
                    "swim_bouts": "has/slash",
                    "stimulus_epochs_v1": "e1",
                    "stimulus_epochs_v2": "e2",
                    "epoch_summary": "s",
                }
            },
            "one run name",
        ),
    ],
)
def test_spec_refusals(tmp_path: Path, changes: dict[str, object], message: str) -> None:
    with pytest.raises(mod.CampaignSpecError, match=message):
        mod.parse_spec(_spec(tmp_path, **changes))


def test_main_plans_without_writing_and_writes_with_apply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(mod, "read_recording_facts", _facts)
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(_spec(tmp_path)))
    tasks_dir = tmp_path / "tasks"

    assert mod.main(["--spec", str(spec_path), "--tasks-dir", str(tasks_dir)]) == 0
    planned = json.loads(capsys.readouterr().out)
    assert planned["applied"] is False and planned["task_count"] == 2
    assert not tasks_dir.exists()

    assert mod.main(["--spec", str(spec_path), "--tasks-dir", str(tasks_dir), "--apply"]) == 0
    applied = json.loads(capsys.readouterr().out)
    assert {entry["outcome"] for entry in applied["tasks"].values()} == {"written"}
    assert len(list(tasks_dir.glob("*.json"))) == 2


def test_main_refuses_with_exit_65(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(_spec(tmp_path, schema="other")))
    assert mod.main(["--spec", str(spec_path), "--tasks-dir", str(tmp_path / "tasks")]) == 65
    assert "refused" in capsys.readouterr().err
