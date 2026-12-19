from __future__ import annotations

import json
from pathlib import Path

from scripts import check_keypoint_review_vocabulary as mod


def _write(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")


def _empty_baseline(path: Path) -> Path:
    mod._write_baseline(path, [])
    return path


def test_owner_may_write_status_and_spell_states(tmp_path: Path) -> None:
    _write(
        tmp_path / "src/fisheye/shared/keypoint_review_state.py",
        "STATES = ('approved', 'needs_review', 'rejected')\n"
        "def write(attrs, payload):\n"
        "    attrs['keypoint_review_status'] = payload\n",
    )
    findings, forbidden = mod.collect(tmp_path / "src/fisheye", repo_root=tmp_path)
    assert findings == [] and forbidden == []


def test_every_direct_status_write_outside_owner_is_forbidden(tmp_path: Path) -> None:
    _write(
        tmp_path / "src/fisheye/writer.py",
        "def a(group, run_attrs, payload):\n"
        "    group.attrs['keypoint_review_status'] = payload\n"
        "    run_attrs['keypoint_review_status'] = payload\n"
        "    group.attrs.update({'keypoint_review_status': payload})\n"
        "    group.attrs.update(keypoint_review_status=payload)\n"
        "    group.attrs.put({'keypoint_review_status': payload})\n"
        "    group.attrs.setdefault('keypoint_review_status', payload)\n"
        "    return group.attrs['keypoint_review_status']\n",
    )
    _, forbidden = mod.collect(tmp_path / "src/fisheye", repo_root=tmp_path)
    assert [item.line for item in forbidden] == [2, 3, 4, 5, 6, 7]
    assert mod.check(
        source_root=Path("src/fisheye"),
        baseline_path=_empty_baseline(tmp_path / "baseline.json"),
        repo_root=tmp_path,
    ) == 1


def test_direct_latest_slot_writes_outside_owner_are_forbidden(tmp_path: Path) -> None:
    _write(
        tmp_path / "src/fisheye/writer.py",
        "def a(parent, parent_attrs, run):\n"
        "    parent.attrs['keypoint_review_status_latest'] = run\n"
        "    parent_attrs['keypoint_review_status_latest'] = run\n"
        "    parent.attrs.update({'keypoint_review_status_latest': run})\n"
        "    return parent.attrs.get('keypoint_review_status_latest')\n",
    )
    _, forbidden = mod.collect(tmp_path / "src/fisheye", repo_root=tmp_path)
    assert [item.line for item in forbidden] == [2, 3, 4]


def test_report_dicts_and_reads_are_not_status_writes(tmp_path: Path) -> None:
    _write(
        tmp_path / "src/fisheye/report.py",
        "def report(group):\n"
        "    payload = {'keypoint_review_status': None}\n"
        "    payload['keypoint_review_status'] = group.attrs.get('keypoint_review_status')\n"
        "    return payload\n",
    )
    findings, forbidden = mod.collect(tmp_path / "src/fisheye", repo_root=tmp_path)
    assert findings == [] and forbidden == []


def test_new_training_eligible_and_new_state_list_fail_against_baseline(
    tmp_path: Path, capsys
) -> None:
    baseline = _empty_baseline(tmp_path / "baseline.json")
    _write(
        tmp_path / "src/fisheye/rows.py",
        "def gate(run):\n"
        "    return run['training_eligible'][:]\n"
        "CHOICES = ['approved', 'pending', 'rejected', 'needs_review']\n"
        "FILTERS = ['any', 'missing']\n",
    )
    assert mod.check(
        source_root=Path("src/fisheye"), baseline_path=baseline, repo_root=tmp_path
    ) == 1
    err = capsys.readouterr().err
    assert "retired_row_flag" in err and "src/fisheye/rows.py:2 (gate)" in err
    assert "vocabulary_copy" in err and "src/fisheye/rows.py:3 (<module>)" in err


def test_grandfathered_entries_pass_and_baseline_only_shrinks(tmp_path: Path) -> None:
    module = tmp_path / "src/fisheye/rows.py"
    _write(
        module,
        "def gate(run):\n"
        "    return run['training_eligible'][:]\n"
        "CHOICES = ('approved', 'rejected')\n",
    )
    baseline = tmp_path / "baseline.json"
    findings, _ = mod.collect(tmp_path / "src/fisheye", repo_root=tmp_path)
    mod._write_baseline(baseline, findings)
    kwargs = dict(source_root=Path("src/fisheye"), baseline_path=baseline, repo_root=tmp_path)
    assert mod.check(**kwargs) == 0

    _write(module, "CHOICES = ('approved', 'rejected')\n")
    assert mod.check(**kwargs) == 0
    payload = json.loads(baseline.read_text(encoding="utf-8"))
    assert payload["retired_row_flag"] == {"count": 0, "entries": {}}
    assert payload["vocabulary_copy"]["count"] == 1


def test_repository_passes_its_committed_baseline() -> None:
    assert mod.check(update_on_shrink=False) == 0
