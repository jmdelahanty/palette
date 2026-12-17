"""Intake auto re-pin: gates, one-line installs, locks, tick verification, rollback.

Every external effect goes through a fake ``Host``: no test reads or writes the
real crontab, runs git against a real repository, reaches GitHub, ssh or LSF,
or sends mail.
"""

from __future__ import annotations

import fcntl
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

from fisheye.utils import intake_auto_repin as job

OLD = "a" * 40
NEW = "b" * 40
KEY = "c" * 64
TAG = job.INTAKE_TAG
START = float((int(time.time()) // 300) * 300 + 61)


def _migrations(versions, additive) -> str:
    methods = ", ".join(f"({v}, 'm{v}', '_m{v}')" for v in versions)
    return (f"MIGRATION_METHODS = ({methods},)\n"
            f"ADDITIVE_MIGRATIONS = frozenset({{{', '.join(map(str, additive))}}})\n"
            "LATEST_MIGRATION_VERSION = MIGRATION_METHODS[-1][0]\n")


class FakeHost(job.Host):
    def __init__(self, world: "World"):
        self.w = world
        self.clock = START
        self.calls: list[list[str]] = []
        self.mail = []

    def now(self):
        return datetime.fromtimestamp(self.clock, tz=timezone.utc)

    def sleep(self, seconds):
        before = self.clock
        self.clock += seconds
        boundary = (int(before) // 300 + 1) * 300
        if self.w.installed and before < boundary <= self.clock:
            self.w.tick(self.clock)

    def send_mail(self, message, alerts):
        self.mail.append(message)
        return {}

    def run(self, argv, *, cwd=None, env=None, timeout=None):
        argv = list(argv)
        self.calls.append(argv)
        w = self.w
        if argv[:2] == ["crontab", "-l"]:
            return job.Result(0, w.crontab)
        if argv[0] == "crontab":
            text = Path(argv[1]).read_text()
            if w.fail_crontab_install and text != w.original_crontab:
                return job.Result(1, "", "crontab: bad file")
            w.crontab = text
            w.installed = text != w.original_crontab
            if w.installed:
                w.installed_epoch = self.clock
            return job.Result(0)
        if argv[0] == "git":
            return self._git(argv[3:], Path(argv[2]))
        if argv[0] == "gh":
            return job.Result(0, json.dumps(w.runs.get(argv[argv.index("--commit") + 1], [])))
        if argv[0] == "ssh":
            return job.Result(w.ssh_rc, "", "" if w.ssh_rc == 0 else "Permission denied (gssapi)")
        if argv[0] == "scripts/deploy_palette_cluster_worktree.sh":
            dest = Path(argv[argv.index("--destination") + 1])
            dest.mkdir(parents=True, exist_ok=True)
            w.heads[str(dest)] = w.heads[str(cwd)]
            if w.on_deploy:
                w.on_deploy()
            return job.Result(0, f"status=deployed\npalette_repo={dest}\npalette_commit={w.heads[str(dest)]}\n")
        if argv[0] == "image-build":
            w.image_calls.append(argv)
            return job.Result(0, "built")
        raise AssertionError(f"unexpected command {argv}")

    def _git(self, args, where):
        w = self.w
        if args[:2] == ["rev-parse", "HEAD"]:
            head = w.heads.get(str(where))
            return job.Result(0, head + "\n") if head else job.Result(128, "", "not a repo")
        if args[0] == "fetch":
            return job.Result(0)
        if args[0] == "rev-parse":
            return job.Result(0, w.main + "\n")
        if args[:2] == ["merge-base", "--is-ancestor"]:
            return job.Result(0 if w.descendant else 1)
        if args[0] == "show":
            sha = args[1].split(":", 1)[0]
            return job.Result(0, w.migrations[sha])
        if args[:2] == ["worktree", "add"]:
            path, sha = args[-2], args[-1]
            Path(path).mkdir(parents=True, exist_ok=True)
            w.heads[path] = sha
            return job.Result(0)
        if args[:2] == ["worktree", "lock"]:
            return job.Result(0)
        raise AssertionError(f"unexpected git {args}")


class World:
    def __init__(self, tmp: Path):
        self.tmp = tmp
        home = tmp / "home"
        self.ops_root = home / ".palette" / "deployments"
        self.cluster_root = tmp / "groups" / "palette-worktrees"
        self.state_dir = tmp / "groups" / "state"
        self.state_dir.mkdir(parents=True)
        for name in ("poller.lock", "registrar.lock"):
            (self.state_dir / name).touch()
        old_ops = self.ops_root / f"ops-{OLD[:8]}"
        old_cluster = self.cluster_root / f"intake-{OLD[:8]}"
        old_ops.mkdir(parents=True)
        old_cluster.mkdir(parents=True)
        self.heads = {str(old_ops): OLD, str(old_cluster): OLD}
        self.crontab = (
            "# m h dom mon dow command\n"
            "0 */3 * * * kinit -R # palette_krb_renew\n"
            f"*/5 * * * * cd {old_ops} && scripts/py -m fisheye.utils.citrus_transfer_v2_poller "
            f"--config cfg.json >> poller.log 2>&1; scripts/py -m fisheye.utils.register_completed_imports "
            f"--config cfg.json >> registrar.log 2>&1 {TAG}\n"
        )
        self.original_crontab = self.crontab
        self.poller_config = home / ".palette" / "citrus_v2_poller.json"
        self.poller_config.parent.mkdir(parents=True, exist_ok=True)
        self.poller_config.write_text(json.dumps({
            "state_dir": str(self.state_dir),
            "submit": {"transport": "ssh", "host": "login1", "repo": str(old_cluster)},
            "writer_host": "ws1",
        }, indent=4) + "\n")
        self.original_config = self.poller_config.read_text()
        self.logs = home / ".palette" / "logs"
        self.logs.mkdir(parents=True)
        (self.logs / "poller.log").write_text("legacy v1 markers ignored: 65\n")
        (self.logs / "registrar.log").write_text("")
        self.main = NEW
        self.descendant = True
        self.migrations = {OLD: _migrations([83], [83]), NEW: _migrations([83, 84], [83, 84])}
        self.runs = {NEW: [{"name": "Main integration", "status": "completed", "conclusion": "success",
                            "createdAt": "2026-12-08T12:00:00Z"}]}
        self.ssh_rc = 0
        self.fail_crontab_install = False
        self.installed = False
        self.installed_epoch = None
        self.tick_poller = "legacy v1 markers ignored: 65\n"
        self.tick_registrar = ""
        self.on_deploy = None
        self.on_tick = None
        self.image_calls = []
        self.config_path = tmp / "auto.json"
        self.config = {
            "main_repo": str(tmp / "repo"),
            "poller_config": str(self.poller_config),
            "ops_root": str(self.ops_root),
            "source_worktree_root": str(tmp / "worktrees"),
            "cluster_deploy_root": str(self.cluster_root),
            "record_dir": str(home / ".palette" / "repin" / "auto"),
            "hold_file": str(home / ".palette" / "repin" / "HOLD"),
            "poller_log": str(self.logs / "poller.log"),
            "registrar_log": str(self.logs / "registrar.log"),
            "lock_timeout_s": 3,
            "alerts": {"to": ["ops@example.org"], "sender": "Intake <intake@example.org>", "send": True},
        }

    def tick(self, clock: float):
        if self.on_tick:
            self.on_tick(clock)
        with (self.logs / "poller.log").open("a") as log:
            log.write(self.tick_poller)
        with (self.logs / "registrar.log").open("a") as log:
            log.write(self.tick_registrar)

    def cfg(self, **overrides) -> job.Config:
        self.config_path.write_text(json.dumps({**self.config, **overrides}))
        return job.Config.load(self.config_path)

    def mark(self, key: str, *markers: str, epoch: float | None = None) -> None:
        for marker in markers:
            path = self.state_dir / f"{key}.{marker}"
            path.touch()
            if epoch is not None:
                os.utime(path, (epoch, epoch))


@pytest.fixture
def world(tmp_path: Path) -> World:
    return World(tmp_path)


def _run(world: World, *, apply=False, adopt=False, **overrides):
    host = FakeHost(world)
    code, receipt = job.run_once(world.cfg(**overrides), host, apply=apply, adopt_live_pin=adopt)
    return code, receipt, host


def _unchanged(world: World) -> bool:
    return world.crontab == world.original_crontab and world.poller_config.read_text() == world.original_config


# ------------------------------------------------------------------ live pin and trigger


def test_up_to_date_is_a_noop(world):
    world.main = OLD
    code, receipt, host = _run(world, apply=True)
    assert (code, receipt["decision"]) == (0, "up_to_date")
    assert _unchanged(world) and not host.mail


def test_observe_mode_changes_nothing_and_alerts_once_per_target(world):
    code, receipt, host = _run(world)
    assert (code, receipt["decision"], receipt["alert"]) == (0, "would_deploy", "sent")
    assert _unchanged(world)
    assert not any(call[0] == "scripts/deploy_palette_cluster_worktree.sh" for call in host.calls)
    _, again, host2 = _run(world)
    assert (again["decision"], again["alert"]) == ("would_deploy", "suppressed")
    assert not host2.mail
    lines = (Path(world.config["record_dir"]) / "auto_repin.log.jsonl").read_text().splitlines()
    assert [json.loads(line)["decision"] for line in lines] == ["would_deploy", "would_deploy"]


def test_a_split_live_pin_stops(world):
    config = json.loads(world.original_config)
    config["submit"]["repo"] = str(world.cluster_root / "intake-dddddddd")
    world.poller_config.write_text(json.dumps(config))
    code, receipt, _ = _run(world, apply=True)
    assert (code, receipt["decision"]) == (1, "live_pin_split")


def test_a_pin_moved_outside_the_job_stops_until_adopted(world):
    _run(world)  # first run adopts OLD
    moved = "e" * 40
    ops = world.ops_root / f"ops-{moved[:8]}"
    cluster = world.cluster_root / f"intake-{moved[:8]}"
    ops.mkdir(parents=True)
    cluster.mkdir(parents=True)
    world.heads.update({str(ops): moved, str(cluster): moved})
    world.migrations[moved] = world.migrations[OLD]
    world.crontab = world.original_crontab = world.crontab.replace(f"ops-{OLD[:8]}", f"ops-{moved[:8]}")
    world.poller_config.write_text(world.original_config.replace(f"intake-{OLD[:8]}", f"intake-{moved[:8]}"))
    world.original_config = world.poller_config.read_text()
    code, receipt, _ = _run(world, apply=True)
    assert (code, receipt["decision"]) == (1, "pin_drift")
    _, adopted, _ = _run(world, adopt=True)
    assert adopted["adopted_pin"] == moved


def test_main_not_descending_from_the_pin_is_refused(world):
    world.descendant = False
    _, receipt, _ = _run(world, apply=True)
    assert receipt["decision"] == "not_descendant"
    assert _unchanged(world)


# ------------------------------------------------------------------ gates


def test_hold_file_pauses_without_alerting(world):
    hold = Path(world.config["hold_file"])
    hold.parent.mkdir(parents=True, exist_ok=True)
    hold.touch()
    _, receipt, host = _run(world, apply=True)
    assert receipt["decision"] == "hold" and not host.mail and _unchanged(world)


@pytest.mark.parametrize("runs, decision, alerts", [
    ([], "main_integration_missing", False),
    ([{"name": "Main integration", "status": "in_progress", "conclusion": "", "createdAt": "1"}],
     "main_integration_pending", False),
    ([{"name": "Main integration", "status": "completed", "conclusion": "failure", "createdAt": "1"}],
     "main_integration_failed", True),
    ([{"name": "Main integration", "status": "completed", "conclusion": "success", "createdAt": "1"},
      {"name": "Main integration", "status": "completed", "conclusion": "cancelled", "createdAt": "2"}],
     "main_integration_failed", True),
])
def test_main_integration_must_have_succeeded_on_the_exact_commit(world, runs, decision, alerts):
    world.runs[NEW] = runs
    _, receipt, host = _run(world, apply=True)
    assert receipt["decision"] == decision
    assert bool(host.mail) is alerts and _unchanged(world)


def test_a_non_additive_migration_needs_jeremy(world):
    world.migrations[NEW] = _migrations([83, 84, 85], [83, 84])
    _, receipt, host = _run(world, apply=True)
    assert receipt["decision"] == "non_additive_migration"
    assert receipt["gates"]["migrations"] == {"live_latest": 83, "new": [84, 85], "non_additive": [85]}
    assert host.mail and _unchanged(world)


def test_the_real_migration_table_parses():
    source = Path(job.__file__).resolve().parents[1] / "registry" / "migrations.py"
    versions, additive = job._literal_migrations(source.read_text())
    assert versions == sorted(versions) and versions[-1] >= 83
    assert additive <= set(versions)


@pytest.mark.parametrize("markers", [("claimed", "submitted"), ("submitted", "registration_failed")])
def test_a_delivery_in_flight_blocks_and_registration_failed_is_not_settled(world, markers):
    world.mark(KEY, *markers)
    _, receipt, host = _run(world, apply=True)
    assert receipt["decision"] == "in_flight"
    assert [k["key"] for k in receipt["gates"]["in_flight"]] == [KEY]
    assert not host.mail and _unchanged(world)


def test_a_delivery_stuck_in_flight_alerts_but_still_blocks(world):
    world.mark(KEY, "submitted", "registration_failed", epoch=START - 3600)
    _, receipt, host = _run(world, apply=True, stale_in_flight_s=600)
    assert receipt["decision"] == "in_flight" and host.mail and _unchanged(world)


@pytest.mark.parametrize("terminal", job.TERMINAL_MARKERS)
def test_terminal_markers_settle_a_delivery(world, terminal):
    world.mark(KEY, "submitted", terminal)
    _, receipt, _ = _run(world)
    assert receipt["decision"] == "would_deploy"


def test_an_unreachable_cluster_host_blocks(world):
    world.ssh_rc = 255
    _, receipt, _ = _run(world, apply=True)
    assert receipt["decision"] == "environment" and _unchanged(world)


# ------------------------------------------------------------------ apply


def test_apply_deploys_changes_exactly_one_line_each_and_verifies_the_tick(world):
    code, receipt, host = _run(world, apply=True)
    assert (code, receipt["decision"]) == (0, "deployed"), receipt
    assert world.crontab == world.original_crontab.replace(f"ops-{OLD[:8]}", f"ops-{NEW[:8]}")
    config = json.loads(world.poller_config.read_text())
    assert config["submit"]["repo"] == str(world.cluster_root / f"intake-{NEW[:8]}")
    assert len(receipt["diff"]["crontab"]) == 2 and len(receipt["diff"]["config"]) == 2
    assert receipt["verification"]["verdict"] == "tick_ok"
    assert receipt["image_build"] == {"mode": "none"}
    state = json.loads((Path(world.config["record_dir"]) / "state.json").read_text())
    assert state["pin"] == NEW
    attempt = Path(receipt["install"]["crontab.before"]).parent
    assert (attempt / "crontab.before").read_text() == world.original_crontab
    assert json.loads((attempt / "receipt.json").read_text())["decision"] == "deployed"
    # A second run is a no-op.
    _, again, _ = _run(world, apply=True)
    assert again["decision"] == "up_to_date"


def test_the_image_hook_runs_after_a_verified_repin_and_never_blocks(world):
    world.config["image_build"] = {"mode": "command", "argv": ["image-build", "{sha}", "{ops_path}"]}
    _, receipt, _ = _run(world, apply=True)
    assert receipt["decision"] == "deployed"
    assert world.image_calls == [["image-build", NEW, str(world.ops_root / f"ops-{NEW[:8]}")]]
    assert receipt["image_build"]["returncode"] == 0


def test_an_intake_line_that_is_not_a_one_line_change_aborts(world):
    world.crontab = world.original_crontab = world.crontab.replace(
        TAG, f"; echo ops-{OLD[:8]} {TAG}")
    code, receipt, _ = _run(world, apply=True)
    assert (code, receipt["decision"]) == (1, "not_one_line")
    assert _unchanged(world)


def test_the_in_flight_check_is_repeated_under_the_locks(world):
    world.on_deploy = lambda: world.mark(KEY, "claimed", "submitted")
    code, receipt, _ = _run(world, apply=True)
    assert (code, receipt["decision"]) == (0, "in_flight")
    assert _unchanged(world)


def test_held_intake_locks_stop_the_install(world):
    with open(world.state_dir / "registrar.lock", "a") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        code, receipt, _ = _run(world, apply=True)
    assert (code, receipt["decision"]) == (1, "locks_busy")
    assert _unchanged(world)


def test_a_failed_install_restores_both_files(world):
    world.fail_crontab_install = True
    code, receipt, _ = _run(world, apply=True)
    assert (code, receipt["decision"]) == (1, "install_failed")
    assert _unchanged(world)


def test_a_failed_tick_rolls_back_and_restores_the_pin(world):
    world.tick_poller = "Traceback (most recent call last):\nImportError: boom\n"
    code, receipt, _ = _run(world, apply=True)
    assert (code, receipt["decision"]) == (1, "rolled_back")
    assert receipt["verification"]["verdict"] == "traceback"
    assert _unchanged(world)
    state = json.loads((Path(world.config["record_dir"]) / "state.json").read_text())
    assert state["pin"] == OLD


def test_no_tick_before_the_deadline_rolls_back(world):
    world.tick_poller = ""
    code, receipt, _ = _run(world, apply=True)
    assert receipt["verification"]["verdict"] == "no_tick"
    assert (code, receipt["decision"]) == (1, "rolled_back") and _unchanged(world)


def test_rollback_never_strands_a_delivery_the_new_pin_submitted(world):
    world.tick_poller = "Traceback (most recent call last):\nValueError: x\n"
    world.on_tick = lambda clock: world.mark(KEY, "claimed", "submitted", epoch=clock)
    code, receipt, _ = _run(world, apply=True)
    assert (code, receipt["decision"]) == (1, "rollback_refused")
    assert receipt["rollback"]["keys"] == [KEY]
    assert world.crontab != world.original_crontab  # the new pin stays live


def test_an_environment_failure_in_the_tick_is_reported_not_rolled_back(world):
    world.tick_poller = "Traceback (most recent call last):\nOSError: [Errno 127] Key has expired: '/groups'\n"
    code, receipt, _ = _run(world, apply=True)
    assert (code, receipt["decision"]) == (1, "deployed_unverified")
    assert "rollback" not in receipt


def test_only_new_keys_failing_registration_fail_the_tick(world):
    old_key = "d" * 64
    world.mark(old_key, "submitted", "registration_refused")
    world.tick_registrar = f"2026-12-08T12:05:10+00:00 registration refused: key={old_key} job=1: stale\n"
    _, ok, _ = _run(world, apply=True)
    assert ok["decision"] == "deployed"

    other = World(world.tmp / "second")
    other.tick_registrar = f"2026-12-08T12:05:10+00:00 registration failed: key={KEY} job=2: boom\n"
    _, failed, _ = _run(other, apply=True)
    assert failed["verification"]["verdict"] == "new_registration_failure"
    assert failed["decision"] == "rolled_back"


# ------------------------------------------------------------------ alerts and config


def test_alerts_without_send_go_only_to_the_outbox(world):
    world.config["alerts"] = {**world.config["alerts"], "send": False}
    _, receipt, host = _run(world)
    assert receipt["alert"] == "outbox_only" and not host.mail
    assert list((Path(world.config["record_dir"]) / "outbox").glob("*.eml"))


def test_alerts_without_a_recipient_are_recorded_only(world):
    world.config["alerts"] = {}
    _, receipt, host = _run(world)
    assert receipt["alert"] == "no_recipient" and not host.mail


def test_a_concurrent_run_exits_quietly(world):
    record = Path(world.config["record_dir"])
    record.mkdir(parents=True)
    with open(record / "job.lock", "a") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        code, receipt, _ = _run(world, apply=True)
    assert (code, receipt["decision"]) == (0, "another_run_active")


@pytest.mark.parametrize("change", [
    {"surprise": 1},
    {"image_build": {"mode": "podman"}},
    {"image_build": {"mode": "command", "argv": []}},
])
def test_bad_configs_are_refused(world, change):
    world.config_path.write_text(json.dumps({**world.config, **change}))
    with pytest.raises(ValueError):
        job.Config.load(world.config_path)
    assert job.main(["--config", str(world.config_path)], host=FakeHost(world)) == job.EXIT_USAGE
