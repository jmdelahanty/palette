"""Labeling emails send labelers to /queue, with the SSH tunnel step for local servers."""

from __future__ import annotations

import email
from email import policy

import pytest

from fisheye.labeling.notifications import (
    LabelingNotificationConfig,
    send_assignment_available_notification,
    send_labeler_added_notification,
)

USER = {
    "user_id": "alice",
    "display_name": "Alice Example",
    "email": "alice@example.org",
    "role": "labeler",
    "status": "active",
}
ASSIGNMENT = {"recording_id": "rec-1", "assignee_user": "alice", "status": "active"}


@pytest.fixture(autouse=True)
def _no_tunnel_env(monkeypatch):
    for name in (
        "PALETTE_LABELING_BASE_URL",
        "PALETTE_LABELING_TUNNEL_LOCAL_PORT",
        "PALETTE_LABELING_TUNNEL_REMOTE_PORT",
        "PALETTE_LABELING_SSH_TARGET",
        "PALETTE_LABELING_REMOTE_HOST",
        "PALETTE_LABELING_REMOTE_BIND_HOST",
    ):
        monkeypatch.delenv(name, raising=False)


def _body(result) -> str:
    assert result["ok"] is True
    with open(result["outbox_eml_path"], "rb") as handle:
        message = email.message_from_binary_file(handle, policy=policy.default)
    return message.get_content()


def _config(tmp_path, base_url):
    return LabelingNotificationConfig(
        mode="outbox", base_url=base_url, outbox_dir=tmp_path
    )


def test_assignment_email_links_queue_and_tunnel_for_local_server(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("PALETTE_LABELING_REMOTE_HOST", "ws1.example.org")

    body = _body(
        send_assignment_available_notification(
            user=USER,
            assignment=ASSIGNMENT,
            config=_config(tmp_path, "http://127.0.0.1:8798"),
        )
    )

    assert (
        "Your labeling queue: http://127.0.0.1:8798/queue?expected_user=alice" in body
    )
    assert "ssh -N -L 8798:127.0.0.1:8798 alice@ws1.example.org" in body
    assert "4. Open http://127.0.0.1:8798/queue in your browser." in body
    assert "/my-datasets" not in body


def test_assignment_email_without_base_url_has_relative_queue_link_and_no_tunnel(
    tmp_path,
):
    body = _body(
        send_assignment_available_notification(
            user=USER, assignment=ASSIGNMENT, config=_config(tmp_path, None)
        )
    )

    assert "Your labeling queue: /queue?expected_user=alice" in body
    assert "ssh -N -L" not in body


def test_labeler_added_email_links_queue(tmp_path):
    body = _body(
        send_labeler_added_notification(
            user=USER, config=_config(tmp_path, "http://127.0.0.1:8798")
        )
    )

    assert "http://127.0.0.1:8798/queue?expected_user=alice" in body
    assert "/my-datasets" not in body


# --- one fixed-user server per labeler: each email names that labeler's own ----


@pytest.fixture
def roster(tmp_path, monkeypatch):
    path = tmp_path / "labeling_fixed_servers.tsv"
    path.write_text(
        "# Palette fixed-user labeling server roster.\n"
        "# Format: user_id<TAB>server_port<TAB>local_tunnel_port<TAB>ssh_target\n"
        "alice\t8799\t8799\talice@ws1.example.org\n"
        "bob\t8800\t9000\tbob@ws1.example.org\n"
        "carol\t8801\n"
    )
    monkeypatch.setenv("PALETTE_LABELING_FIXED_ROSTER", str(path))
    return path


def _assignment_body(tmp_path, user_id, base_url):
    user = {**USER, "user_id": user_id, "email": f"{user_id}@example.org"}
    assignment = {**ASSIGNMENT, "assignee_user": user_id}
    return _body(
        send_assignment_available_notification(
            user=user, assignment=assignment, config=_config(tmp_path / "out", base_url)
        )
    )


@pytest.mark.parametrize(
    "base_url", ["http://localhost:8765", "http://127.0.0.1:8765", None]
)
def test_a_labeler_in_the_roster_is_sent_to_their_own_server(
    tmp_path, roster, base_url
):
    alice = _assignment_body(tmp_path, "alice", base_url)
    assert (
        "Your labeling queue: http://localhost:8799/queue?expected_user=alice" in alice
    )
    assert "ssh -N -L 8799:127.0.0.1:8799 alice@ws1.example.org" in alice
    assert "4. Open http://localhost:8799/queue in your browser." in alice
    assert "8765" not in alice

    # A different port on the labeler's laptop than on the workstation.
    bob = _assignment_body(tmp_path, "bob", base_url)
    assert "Your labeling queue: http://localhost:9000/queue?expected_user=bob" in bob
    assert "ssh -N -L 9000:127.0.0.1:8800 bob@ws1.example.org" in bob
    assert "8765" not in bob and "8799" not in bob


def test_roster_row_without_ports_or_target_falls_back_like_the_roster_script(
    tmp_path, roster, monkeypatch
):
    monkeypatch.setenv("PALETTE_LABELING_REMOTE_HOST", "ws1.example.org")
    carol = _assignment_body(tmp_path, "carol", "http://localhost:8765")
    assert "http://localhost:8801/queue?expected_user=carol" in carol
    assert "ssh -N -L 8801:127.0.0.1:8801 carol@ws1.example.org" in carol


def test_the_tunnel_variables_of_one_server_do_not_leak_into_another_labelers_email(
    tmp_path, roster, monkeypatch
):
    # The operator's shell (or a server process) may carry one server's values.
    monkeypatch.setenv("PALETTE_LABELING_TUNNEL_LOCAL_PORT", "8797")
    monkeypatch.setenv("PALETTE_LABELING_TUNNEL_REMOTE_PORT", "8797")
    monkeypatch.setenv("PALETTE_LABELING_SSH_TARGET", "admin@ws1.example.org")
    bob = _assignment_body(tmp_path, "bob", "http://localhost:8797")
    assert "ssh -N -L 9000:127.0.0.1:8800 bob@ws1.example.org" in bob
    assert "8797" not in bob and "admin@" not in bob


def test_a_shared_service_address_and_labelers_outside_the_roster_are_unchanged(
    tmp_path, roster
):
    shared = _assignment_body(tmp_path, "alice", "https://labeling.example.org")
    assert (
        "Your labeling queue: https://labeling.example.org/queue?expected_user=alice"
        in shared
    )
    assert "ssh -N -L" not in shared

    dave = _assignment_body(tmp_path, "dave", "http://localhost:8765")
    assert "Your labeling queue: http://localhost:8765/queue?expected_user=dave" in dave
    assert "ssh -N -L 8765:127.0.0.1:8765 dave@<workstation-hostname>" in dave


def test_labeler_added_email_uses_the_roster_too(tmp_path, roster):
    body = _body(
        send_labeler_added_notification(
            user={**USER, "user_id": "bob"},
            config=_config(tmp_path / "out", "http://localhost:8765"),
        )
    )
    assert "http://localhost:9000/queue?expected_user=bob" in body
    assert "ssh -N -L 9000:127.0.0.1:8800 bob@ws1.example.org" in body
