from __future__ import annotations

from pathlib import Path

import pytest

import scripts.ci_pytest_timings as timings
from scripts.ci_pytest_junit_summary import summarize_junit_reports
from scripts.ci_pytest_timings import (
    baseline_coverage,
    build_duration_baseline,
    measured_duration_seconds,
    recorded_duration_seconds,
    report_coverage,
    runtime_source_sha256,
)
from scripts.run_ci_pytest_shards_local import build_shard_command


def _write_junit(path: Path, body: str) -> Path:
    path.write_text(
        f'<?xml version="1.0" encoding="utf-8"?><testsuites>{body}</testsuites>',
        encoding="utf-8",
    )
    return path


def test_summary_aggregates_parameterized_cases_by_file(tmp_path: Path) -> None:
    report = _write_junit(
        tmp_path / "shard.xml",
        """
        <testsuite name="pytest">
          <testcase classname="tests.unit.test_alpha" name="test_a[one]"
                    file="tests/unit/test_alpha.py" time="1.25" />
          <testcase classname="tests.unit.test_alpha" name="test_a[two]"
                    file="tests/unit/test_alpha.py" time="2.5" />
          <testcase classname="tests.unit.test_beta" name="test_b"
                    file="tests/unit/test_beta.py" time="0.125" />
        </testsuite>
        """,
    )

    summary = summarize_junit_reports([report], shard_index=3)

    assert summary["schema_id"] == "palette.ci_pytest_file_durations"
    assert summary["schema_version"] == 1
    assert summary["shard_index"] == 3
    assert summary["testcase_count"] == 3
    assert summary["duration_seconds"] == 3.875
    assert summary["files"] == {
        "tests/unit/test_alpha.py": {
            "testcase_count": 2,
            "duration_seconds": 3.75,
        },
        "tests/unit/test_beta.py": {
            "testcase_count": 1,
            "duration_seconds": 0.125,
        },
    }


def test_summary_combines_isolated_and_remainder_reports(tmp_path: Path) -> None:
    remainder = _write_junit(
        tmp_path / "pytest-shard-4.xml",
        """
        <testsuite name="remainder">
          <testcase classname="tests.unit.test_alpha" name="test_a"
                    file="tests/unit/test_alpha.py" time="1.25" />
        </testsuite>
        """,
    )
    isolated = _write_junit(
        tmp_path / "pytest-shard-4.subject-mask-finalizer.xml",
        """
        <testsuite name="isolated">
          <testcase classname="tests.unit.test_finalize_subject_masks"
                    name="test_finalizer"
                    file="tests/unit/test_finalize_subject_masks.py" time="2.5" />
        </testsuite>
        """,
    )

    summary = summarize_junit_reports(
        [remainder, isolated],
        shard_index=4,
    )

    assert summary["source_reports"] == [isolated.name, remainder.name]
    assert summary["testcase_count"] == 2
    assert summary["duration_seconds"] == 3.75
    assert summary["files"] == {
        "tests/unit/test_alpha.py": {
            "testcase_count": 1,
            "duration_seconds": 1.25,
        },
        "tests/unit/test_finalize_subject_masks.py": {
            "testcase_count": 1,
            "duration_seconds": 2.5,
        },
    }


@pytest.mark.parametrize(
    "classname",
    ["tests.unit.test_alpha", "tests.unit.test_alpha.TestCases"],
)
def test_summary_uses_classname_when_legacy_file_attribute_is_absent(
    tmp_path: Path,
    classname: str,
) -> None:
    report = _write_junit(
        tmp_path / "shard.xml",
        f'<testsuite><testcase classname="{classname}" '
        'name="test_a" time="1" /></testsuite>',
    )

    summary = summarize_junit_reports([report], shard_index=0)

    assert summary["files"] == {
        "tests/unit/test_alpha.py": {
            "testcase_count": 1,
            "duration_seconds": 1.0,
        }
    }


def test_summary_attributes_imported_cases_to_collector_module(tmp_path: Path) -> None:
    report = _write_junit(
        tmp_path / "shard.xml",
        '<testsuite><testcase '
        'classname="tests.unit.test_collector" name="test_a" '
        'file="tests/unit/shared_cases.py" time="2" /></testsuite>',
    )

    summary = summarize_junit_reports([report], shard_index=0)

    assert summary["files"] == {
        "tests/unit/test_collector.py": {
            "testcase_count": 1,
            "duration_seconds": 2.0,
        }
    }


@pytest.mark.parametrize("duration", ["-1", "nan", "infinity", "bad"])
def test_summary_rejects_invalid_durations(
    tmp_path: Path,
    duration: str,
) -> None:
    report = _write_junit(
        tmp_path / "shard.xml",
        '<testsuite><testcase classname="tests.unit.test_alpha" '
        f'name="test_a" time="{duration}" /></testsuite>',
    )

    with pytest.raises(ValueError, match="invalid duration"):
        summarize_junit_reports([report], shard_index=0)


def test_summary_rejects_unsafe_paths(tmp_path: Path) -> None:
    report = _write_junit(
        tmp_path / "shard.xml",
        '<testsuite><testcase name="test_a" '
        'file="../test_alpha.py" time="1" /></testsuite>',
    )

    with pytest.raises(ValueError, match="unsafe file path"):
        summarize_junit_reports([report], shard_index=0)


def test_local_shard_command_matches_hosted_ci_and_isolates_pytest_state(
    tmp_path: Path,
) -> None:
    command = build_shard_command(
        shard_index=3,
        shard_count=12,
        shard_root=tmp_path / "shard-03",
    )

    assert command[1].endswith("scripts/ci_pytest_shard.py")
    assert command[2:6] == ["--shard-index", "3", "--shard-count", "12"]
    assert "not gpu" in command
    assert "--durations=25" in command
    assert any(argument.startswith("--junitxml=") for argument in command)
    assert any(argument.startswith("--basetemp=") for argument in command)
    assert any(argument.startswith("cache_dir=") for argument in command)


def test_duration_baseline_is_hash_bound_and_falls_back_after_source_change(
    tmp_path: Path,
) -> None:
    test_file = tmp_path / "tests/unit/test_alpha.py"
    test_file.parent.mkdir(parents=True)
    test_file.write_text("def test_alpha():\n    assert True\n", encoding="utf-8")
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(
        """{
          "schema_id": "palette.ci_pytest_file_durations",
          "schema_version": 1,
          "files": {
            "tests/unit/test_alpha.py": {
              "duration_seconds": 12.5,
              "testcase_count": 1
            }
          }
        }""",
        encoding="utf-8",
    )
    baseline = build_duration_baseline(
        [summary_path],
        repository_root=tmp_path,
        source_ref="local-test",
        recorded_at_utc="2026-08-14T00:00:00Z",
    )

    assert measured_duration_seconds(
        test_file,
        repository_root=tmp_path,
        baseline=baseline,
    ) == 12.5

    test_file.write_text("def test_alpha():\n    assert False\n", encoding="utf-8")
    assert (
        measured_duration_seconds(
            test_file,
            repository_root=tmp_path,
            baseline=baseline,
        )
        is None
    )
    # Scheduling keeps the recorded runtime of an edited file.
    assert recorded_duration_seconds(
        test_file,
        repository_root=tmp_path,
        baseline=baseline,
    ) == 12.5
    unrecorded = tmp_path / "tests/unit/test_beta.py"
    unrecorded.write_text("def test_beta():\n    assert True\n", encoding="utf-8")
    assert (
        recorded_duration_seconds(
            unrecorded,
            repository_root=tmp_path,
            baseline=baseline,
        )
        is None
    )
    assert baseline_coverage(
        [test_file, unrecorded],
        repository_root=tmp_path,
        baseline=baseline,
    ) == {
        "current": [],
        "stale": ["tests/unit/test_alpha.py"],
        "unrecorded": ["tests/unit/test_beta.py"],
    }
    report = report_coverage(
        [test_file, unrecorded],
        repository_root=tmp_path,
        baseline=baseline,
    )
    assert "2 test files, 0 current, 1 stale, 1 unrecorded" in report
    assert "1 of 2 test files have no recorded runtime" in report


def test_duration_baseline_can_skip_timed_files_absent_from_the_checkout(
    tmp_path: Path,
) -> None:
    test_file = tmp_path / "tests/unit/test_alpha.py"
    test_file.parent.mkdir(parents=True)
    test_file.write_text("def test_alpha():\n    assert True\n", encoding="utf-8")
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(
        """{
          "schema_id": "palette.ci_pytest_file_durations",
          "schema_version": 1,
          "files": {
            "tests/unit/test_alpha.py": {
              "duration_seconds": 2.0,
              "testcase_count": 1
            },
            "tests/unit/test_only_in_a_pull_request.py": {
              "duration_seconds": 9.0,
              "testcase_count": 3
            }
          }
        }""",
        encoding="utf-8",
    )
    second_summary_path = tmp_path / "second-summary.json"
    second_summary_path.write_text(
        """{
          "schema_id": "palette.ci_pytest_file_durations",
          "schema_version": 1,
          "files": {
            "tests/unit/test_alpha.py": {
              "duration_seconds": 4.0,
              "testcase_count": 1
            }
          }
        }""",
        encoding="utf-8",
    )
    summaries = [summary_path, second_summary_path]
    arguments = {
        "repository_root": tmp_path,
        "source_ref": "local-test",
        "recorded_at_utc": "2026-12-24T00:00:00Z",
    }

    with pytest.raises(FileNotFoundError, match="test_only_in_a_pull_request"):
        build_duration_baseline(summaries, **arguments)
    baseline = build_duration_baseline(summaries, skip_missing=True, **arguments)
    assert list(baseline["files"]) == ["tests/unit/test_alpha.py"]
    assert baseline["files"]["tests/unit/test_alpha.py"]["sample_count"] == 2
    # The skipped file was timed once; only written files count.
    assert baseline["generated_from"]["minimum_file_sample_count"] == 2


def test_recorded_runtime_has_a_floor_of_fifty_milliseconds(tmp_path: Path) -> None:
    test_file = tmp_path / "tests/unit/test_alpha.py"
    test_file.parent.mkdir(parents=True)
    test_file.write_text("def test_alpha():\n    assert True\n", encoding="utf-8")
    arguments = {"repository_root": tmp_path}
    for recorded, expected in ((0.0, 0.05), (0.049, 0.05), (0.051, 0.051)):
        baseline = {
            "files": {
                "tests/unit/test_alpha.py": {
                    "duration_seconds_p75": recorded,
                    "source_sha256": runtime_source_sha256(test_file, **arguments),
                }
            }
        }
        assert (
            measured_duration_seconds(test_file, baseline=baseline, **arguments)
            == expected
        )
        assert (
            recorded_duration_seconds(test_file, baseline=baseline, **arguments)
            == expected
        )


def test_report_exits_zero_on_coverage_and_fails_only_on_a_corrupt_baseline(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert timings.main(["--report"]) == 0
    assert "test files" in capsys.readouterr().out

    # No baseline at all is a coverage finding, not an error.
    assert timings.main(["--report", "--output", str(tmp_path / "absent.json")]) == 0
    assert "0 current, 0 stale" in capsys.readouterr().out

    truncated = tmp_path / "truncated.json"
    truncated.write_text('{"schema_id": "palette.ci_pytest_duration_baseline",')
    with pytest.raises(ValueError):
        timings.main(["--report", "--output", str(truncated)])
    wrong_schema = tmp_path / "wrong-schema.json"
    wrong_schema.write_text('{"schema_id": "other", "schema_version": 1, "files": {}}')
    with pytest.raises(ValueError, match="Invalid pytest duration baseline schema"):
        timings.main(["--report", "--output", str(wrong_schema)])


def test_refresh_records_the_ci_runs_the_baseline_came_from(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    test_file = tmp_path / "tests/unit/test_alpha.py"
    test_file.parent.mkdir(parents=True)
    test_file.write_text("def test_alpha():\n    assert True\n", encoding="utf-8")

    def fake_gh(arguments: list[str]) -> str:
        artifact = (
            Path(arguments[arguments.index("--dir") + 1]) / "pytest-duration-shard-0"
        )
        artifact.mkdir(parents=True)
        (artifact / "pytest-shard-0.json").write_text(
            """{
              "schema_id": "palette.ci_pytest_file_durations",
              "schema_version": 1,
              "files": {
                "tests/unit/test_alpha.py": {
                  "duration_seconds": 3.0,
                  "testcase_count": 1
                }
              }
            }""",
            encoding="utf-8",
        )
        return ""

    monkeypatch.setattr(timings, "_gh", fake_gh)
    monkeypatch.setattr(timings, "REPOSITORY_ROOT", tmp_path)
    output = tmp_path / "baseline.json"

    assert (
        timings.main(
            [
                "--run-id", "200", "--run-id", "100", "--output", str(output),
                "--source-ref", "abc", "--recorded-at-utc", "2026-12-24T00:00:00Z",
            ]
        )
        == 0
    )
    baseline = timings.load_duration_baseline(output)
    assert baseline["generated_from"] == {
        "ci_run_ids": [100, 200],
        "minimum_file_sample_count": 2,
        "recorded_at_utc": "2026-12-24T00:00:00Z",
        "source_ref": "abc",
        "summary_count": 2,
    }
    assert baseline["files"]["tests/unit/test_alpha.py"]["sample_count"] == 2


def test_latest_successful_run_ids_asks_gh_for_successful_ci_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []

    def fake_gh(arguments: list[str]) -> str:
        calls.append(list(arguments))
        return '[{"databaseId": 22}, {"databaseId": 11}]'

    monkeypatch.setattr(timings, "_gh", fake_gh)

    assert timings.latest_successful_run_ids(2) == ["22", "11"]
    (call,) = calls
    assert call[:2] == ["run", "list"]
    assert call[call.index("--workflow") + 1] == "ci.yml"
    assert call[call.index("--status") + 1] == "success"
    assert call[call.index("--limit") + 1] == "2"
    with pytest.raises(ValueError, match="count must be positive"):
        timings.latest_successful_run_ids(0)
    assert len(calls) == 1


def test_download_run_summaries_collects_each_run_and_refuses_empty_ones(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_gh(arguments: list[str]) -> str:
        assert arguments[:2] == ["run", "download"]
        assert arguments[arguments.index("--pattern") + 1] == "pytest-duration-shard-*"
        run_id = arguments[2]
        target = Path(arguments[arguments.index("--dir") + 1])
        if run_id != "30":
            for shard in (1, 0):
                artifact = target / f"pytest-duration-shard-{shard}"
                artifact.mkdir(parents=True)
                (artifact / f"pytest-shard-{shard}.json").write_text("{}")
                (artifact / f"pytest-shard-{shard}.xml").write_text("<x/>")
        return ""

    monkeypatch.setattr(timings, "_gh", fake_gh)

    summaries = timings.download_run_summaries(["10", "20"], tmp_path)
    assert [path.relative_to(tmp_path).as_posix() for path in summaries] == [
        "10/pytest-duration-shard-0/pytest-shard-0.json",
        "10/pytest-duration-shard-1/pytest-shard-1.json",
        "20/pytest-duration-shard-0/pytest-shard-0.json",
        "20/pytest-duration-shard-1/pytest-shard-1.json",
    ]
    with pytest.raises(FileNotFoundError, match="CI run 30 has no duration summaries"):
        timings.download_run_summaries(["30"], tmp_path)
    with pytest.raises(ValueError, match="Invalid CI run ID"):
        timings.download_run_summaries(["../x"], tmp_path)


def test_refine_collector_runtime_identity_includes_shared_case_source(
    tmp_path: Path,
) -> None:
    collector = (
        tmp_path
        / "tests/unit/fisheye/test_refine_online_coordinate_loading.py"
    )
    helper = (
        tmp_path
        / "tests/unit/fisheye/refine_online_coordinate_contract_cases.py"
    )
    collector.parent.mkdir(parents=True)
    collector.write_text("from .refine_online_coordinate_contract_cases import *\n")
    helper.write_text("def test_case():\n    assert True\n")
    before = runtime_source_sha256(collector, repository_root=tmp_path)

    helper.write_text("def test_case():\n    assert False\n")

    assert runtime_source_sha256(collector, repository_root=tmp_path) != before
