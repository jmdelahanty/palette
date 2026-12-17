"""Email/outbox notifications for Palette web labeling workflows."""

from __future__ import annotations

import json
import os
import re
import smtplib  # noqa: F401 -- tests patch fisheye.labeling.notifications.smtplib.SMTP
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from email.message import EmailMessage
from pathlib import Path
from typing import Mapping
from urllib.parse import quote, urlparse

from fisheye.shared.email_delivery import SmtpConfig, build_message, send, write_outbox


NOTIFICATION_MODES = ("disabled", "outbox", "smtp")
NOTIFICATION_MODE_ENV_VAR = "PALETTE_LABELING_NOTIFICATION_MODE"
NOTIFICATION_FROM_ENV_VAR = "PALETTE_LABELING_NOTIFICATION_FROM"
NOTIFICATION_BASE_URL_ENV_VAR = "PALETTE_LABELING_BASE_URL"
NOTIFICATION_OUTBOX_ENV_VAR = "PALETTE_LABELING_NOTIFICATION_OUTBOX"
NOTIFICATION_TUNNEL_LOCAL_PORT_ENV_VAR = "PALETTE_LABELING_TUNNEL_LOCAL_PORT"
NOTIFICATION_TUNNEL_REMOTE_PORT_ENV_VAR = "PALETTE_LABELING_TUNNEL_REMOTE_PORT"
NOTIFICATION_TUNNEL_SSH_TARGET_ENV_VAR = "PALETTE_LABELING_SSH_TARGET"
NOTIFICATION_TUNNEL_REMOTE_HOST_ENV_VAR = "PALETTE_LABELING_REMOTE_HOST"
NOTIFICATION_TUNNEL_REMOTE_BIND_HOST_ENV_VAR = "PALETTE_LABELING_REMOTE_BIND_HOST"
FIXED_ROSTER_ENV_VAR = "PALETTE_LABELING_FIXED_ROSTER"
DEFAULT_FIXED_ROSTER = "~/.palette/labeling_fixed_servers.tsv"
SMTP_HOST_ENV_VAR = "PALETTE_LABELING_SMTP_HOST"
SMTP_PORT_ENV_VAR = "PALETTE_LABELING_SMTP_PORT"
SMTP_USERNAME_ENV_VAR = "PALETTE_LABELING_SMTP_USERNAME"
SMTP_PASSWORD_ENV_VAR = "PALETTE_LABELING_SMTP_PASSWORD"
SMTP_STARTTLS_ENV_VAR = "PALETTE_LABELING_SMTP_STARTTLS"
SMTP_SSL_ENV_VAR = "PALETTE_LABELING_SMTP_SSL"

DEFAULT_NOTIFICATION_MODE = "outbox"
DEFAULT_NOTIFICATION_FROM = "Palette Labeling <palette-labeling@localhost>"
DEFAULT_NOTIFICATION_OUTBOX = "~/.palette/labeling_email_outbox"
LABELER_QUEUE_PAGE_PATH = "/queue"


@dataclass(frozen=True)
class LabelingNotificationConfig:
    mode: str = DEFAULT_NOTIFICATION_MODE
    sender: str = DEFAULT_NOTIFICATION_FROM
    base_url: str | None = None
    outbox_dir: Path = Path(DEFAULT_NOTIFICATION_OUTBOX).expanduser()
    smtp_host: str | None = None
    smtp_port: int = 587
    smtp_username: str | None = None
    smtp_password: str | None = None
    smtp_starttls: bool = True
    smtp_ssl: bool = False

    @classmethod
    def from_env(
        cls,
        *,
        mode: str | None = None,
        base_url: str | None = None,
    ) -> "LabelingNotificationConfig":
        mode_value = str(mode or os.environ.get(NOTIFICATION_MODE_ENV_VAR) or DEFAULT_NOTIFICATION_MODE).strip().lower()
        if mode_value not in NOTIFICATION_MODES:
            raise ValueError(f"notification mode must be one of: {', '.join(NOTIFICATION_MODES)}")
        try:
            smtp_port = int(os.environ.get(SMTP_PORT_ENV_VAR) or "587")
        except ValueError:
            smtp_port = 587
        return cls(
            mode=mode_value,
            sender=str(os.environ.get(NOTIFICATION_FROM_ENV_VAR) or DEFAULT_NOTIFICATION_FROM),
            base_url=_normalize_base_url(base_url if base_url is not None else os.environ.get(NOTIFICATION_BASE_URL_ENV_VAR)),
            outbox_dir=Path(os.environ.get(NOTIFICATION_OUTBOX_ENV_VAR) or DEFAULT_NOTIFICATION_OUTBOX).expanduser(),
            smtp_host=_normalize_optional_text(os.environ.get(SMTP_HOST_ENV_VAR)),
            smtp_port=smtp_port,
            smtp_username=_normalize_optional_text(os.environ.get(SMTP_USERNAME_ENV_VAR)),
            smtp_password=_normalize_optional_text(os.environ.get(SMTP_PASSWORD_ENV_VAR)),
            smtp_starttls=_env_truthy(os.environ.get(SMTP_STARTTLS_ENV_VAR), default=True),
            smtp_ssl=_env_truthy(os.environ.get(SMTP_SSL_ENV_VAR), default=False),
        )


@dataclass(frozen=True)
class LabelingNotification:
    kind: str
    to_email: str
    to_user: str
    subject: str
    text_body: str
    html_body: str | None = None


def send_labeler_added_notification(
    *,
    user: Mapping[str, object],
    actor_user: str | None = None,
    config: LabelingNotificationConfig | None = None,
) -> dict[str, object]:
    """Notify a user that their Palette labeling user row is active/available."""

    config = config or LabelingNotificationConfig.from_env()
    notification = _build_labeler_added_notification(user, base_url=config.base_url)
    return send_labeling_notification(
        notification,
        actor_user=actor_user,
        config=config,
        context={
            "user_id": notification.to_user,
            "role": str(user.get("role") or ""),
            "status": str(user.get("status") or ""),
        },
    )


def send_assignment_available_notification(
    *,
    user: Mapping[str, object] | None,
    assignment: Mapping[str, object],
    actor_user: str | None = None,
    config: LabelingNotificationConfig | None = None,
) -> dict[str, object]:
    """Notify a labeler that a recording assignment is available."""

    config = config or LabelingNotificationConfig.from_env()
    assignment_status = str(assignment.get("status") or "").strip()
    if assignment_status and assignment_status != "active":
        return _skipped_result(
            kind="assignment_available",
            to_user=str(assignment.get("assignee_user") or ""),
            reason="assignment_not_active",
            details="Assignment notifications are only sent for active assignments.",
        )
    notification = _build_assignment_available_notification(
        user=user,
        assignment=assignment,
        base_url=config.base_url,
    )
    return send_labeling_notification(
        notification,
        actor_user=actor_user,
        config=config,
        context={
            "recording_id": str(assignment.get("recording_id") or ""),
            "assignee_user": notification.to_user,
            "status": assignment_status,
        },
    )


def send_labeling_notification(
    notification: LabelingNotification,
    *,
    actor_user: str | None = None,
    config: LabelingNotificationConfig | None = None,
    context: Mapping[str, object] | None = None,
) -> dict[str, object]:
    config = config or LabelingNotificationConfig.from_env()
    if config.mode == "disabled":
        return _skipped_result(
            kind=notification.kind,
            to_user=notification.to_user,
            reason="notifications_disabled",
            details=f"{NOTIFICATION_MODE_ENV_VAR}=disabled.",
            context=context,
        )
    if not notification.to_email:
        return _skipped_result(
            kind=notification.kind,
            to_user=notification.to_user,
            reason="missing_recipient_email",
            details="The labeling user row does not have an email address.",
            context=context,
        )

    message = _build_email_message(notification, config=config, actor_user=actor_user)
    if config.mode == "outbox":
        return _write_outbox_message(message, notification=notification, config=config, context=context)
    if config.mode == "smtp":
        return _send_smtp_message(message, notification=notification, config=config, context=context)
    return _skipped_result(
        kind=notification.kind,
        to_user=notification.to_user,
        reason="unsupported_notification_mode",
        details=f"Unsupported notification mode: {config.mode}",
        context=context,
    )


def _build_labeler_added_notification(
    user: Mapping[str, object],
    *,
    base_url: str | None,
) -> LabelingNotification:
    user_id = str(user.get("user_id") or "").strip()
    role = str(user.get("role") or "labeler").strip() or "labeler"
    status = str(user.get("status") or "active").strip() or "active"
    display_name = str(user.get("display_name") or user_id).strip() or user_id
    email = str(user.get("email") or "").strip()
    connection = _labeler_connection(user_id, base_url=base_url)
    queue_url = _labeler_queue_url(user_id, base_url=connection.base_url)
    subject = f"Palette labeling access added: {user_id}"
    body = "\n".join(
        [
            f"Hi {display_name},",
            "",
            "You have been added to the Palette web labeling system.",
            "",
            f"Username: {user_id}",
            f"Role: {role}",
            f"Status: {status}",
            "",
            "Use this username when opening the labeling website.",
            f"Your labeling queue: {queue_url}",
            *_fixed_user_tunnel_instruction_lines(
                user_id,
                base_url=connection.base_url,
                remote_port=connection.remote_port,
                ssh_target=connection.ssh_target,
            ),
            "",
            "If the page says your browser identity does not match, contact the operator and include the username above.",
        ]
    )
    return LabelingNotification(
        kind="labeler_added",
        to_email=email,
        to_user=user_id,
        subject=subject,
        text_body=body,
    )


def _build_assignment_available_notification(
    *,
    user: Mapping[str, object] | None,
    assignment: Mapping[str, object],
    base_url: str | None,
) -> LabelingNotification:
    assignee_user = str(assignment.get("assignee_user") or (user or {}).get("user_id") or "").strip()
    display_name = str((user or {}).get("display_name") or assignee_user).strip() or assignee_user
    email = str((user or {}).get("email") or "").strip()
    recording_id = str(assignment.get("recording_id") or "").strip()
    notes = str(assignment.get("notes") or "").strip()
    connection = _labeler_connection(assignee_user, base_url=base_url)
    queue_url = _labeler_queue_url(assignee_user, base_url=connection.base_url)
    subject = f"Palette dataset available for labeling: {recording_id}"
    lines = [
        f"Hi {display_name},",
        "",
        "A Palette labeling dataset has been assigned to you.",
        "",
        f"Username: {assignee_user}",
        f"Recording: {recording_id}",
        f"Your labeling queue: {queue_url}",
        *_fixed_user_tunnel_instruction_lines(
            assignee_user,
            base_url=connection.base_url,
            remote_port=connection.remote_port,
            ssh_target=connection.ssh_target,
        ),
    ]
    if notes:
        lines.extend(["", f"Operator notes: {notes}"])
    lines.extend(
        [
            "",
            "Open your labeling queue and start the available review tasks from there.",
            "If the page says your browser identity does not match, contact the operator and include the username above.",
        ]
    )
    return LabelingNotification(
        kind="assignment_available",
        to_email=email,
        to_user=assignee_user,
        subject=subject,
        text_body="\n".join(lines),
    )


def _build_email_message(
    notification: LabelingNotification,
    *,
    config: LabelingNotificationConfig,
    actor_user: str | None,
) -> EmailMessage:
    headers = {
        "X-Palette-Labeling-Notification-Kind": notification.kind,
        "X-Palette-Labeling-User": notification.to_user,
    }
    if actor_user:
        headers["X-Palette-Labeling-Actor"] = str(actor_user)
    return build_message(
        sender=config.sender,
        to=notification.to_email,
        subject=notification.subject,
        text_body=notification.text_body,
        html_body=notification.html_body,
        headers=headers,
        message_id_domain="palette-labeling.local",
        localtime=False,
    )


def _write_outbox_message(
    message: EmailMessage,
    *,
    notification: LabelingNotification,
    config: LabelingNotificationConfig,
    context: Mapping[str, object] | None,
) -> dict[str, object]:
    outbox_dir = config.outbox_dir
    notification_id = str(uuid.uuid4())
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe_user = _safe_file_token(notification.to_user or "unknown")
    stem = f"{stamp}_{notification.kind}_{safe_user}_{notification_id}"
    eml_path = write_outbox(message, outbox_dir, stem)
    json_path = outbox_dir / f"{stem}.json"
    payload = _result_payload(
        ok=True,
        notification_id=notification_id,
        status="queued",
        transport="outbox",
        notification=notification,
        context=context,
        extra={
            "outbox_eml_path": str(eml_path),
            "outbox_json_path": str(json_path),
            "sent": False,
            "queued": True,
        },
    )
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def _send_smtp_message(
    message: EmailMessage,
    *,
    notification: LabelingNotification,
    config: LabelingNotificationConfig,
    context: Mapping[str, object] | None,
) -> dict[str, object]:
    if not config.smtp_host:
        return _failed_result(
            kind=notification.kind,
            to_user=notification.to_user,
            reason="missing_smtp_host",
            details=f"Set {SMTP_HOST_ENV_VAR} or use {NOTIFICATION_MODE_ENV_VAR}=outbox.",
            context=context,
        )
    notification_id = str(uuid.uuid4())
    try:
        send(
            message,
            SmtpConfig(
                host=config.smtp_host,
                port=config.smtp_port,
                username=config.smtp_username,
                password=config.smtp_password,
                starttls=config.smtp_starttls,
                ssl=config.smtp_ssl,
            ),
        )
    except Exception as exc:
        return _failed_result(
            kind=notification.kind,
            to_user=notification.to_user,
            reason="smtp_send_failed",
            details=str(exc),
            context=context,
        )
    return _result_payload(
        ok=True,
        notification_id=notification_id,
        status="sent",
        transport="smtp",
        notification=notification,
        context=context,
        extra={"sent": True, "queued": False},
    )


def _result_payload(
    *,
    ok: bool,
    notification_id: str | None,
    status: str,
    transport: str,
    notification: LabelingNotification,
    context: Mapping[str, object] | None,
    extra: Mapping[str, object] | None = None,
) -> dict[str, object]:
    return {
        "ok": bool(ok),
        "schema": "palette.web_labeling_notification_result.v1",
        "notification_id": notification_id,
        "status": status,
        "transport": transport,
        "kind": notification.kind,
        "to_user": notification.to_user,
        "to_email": notification.to_email,
        "subject": notification.subject,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "context": dict(context or {}),
        **dict(extra or {}),
    }


def _skipped_result(
    *,
    kind: str,
    to_user: str,
    reason: str,
    details: str,
    context: Mapping[str, object] | None = None,
) -> dict[str, object]:
    return {
        "ok": False,
        "schema": "palette.web_labeling_notification_result.v1",
        "notification_id": None,
        "status": "skipped",
        "transport": "none",
        "kind": kind,
        "to_user": to_user,
        "reason": reason,
        "details": details,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "context": dict(context or {}),
        "sent": False,
        "queued": False,
    }


def _failed_result(
    *,
    kind: str,
    to_user: str,
    reason: str,
    details: str,
    context: Mapping[str, object] | None = None,
) -> dict[str, object]:
    return {
        "ok": False,
        "schema": "palette.web_labeling_notification_result.v1",
        "notification_id": None,
        "status": "failed",
        "transport": "smtp",
        "kind": kind,
        "to_user": to_user,
        "reason": reason,
        "details": details,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "context": dict(context or {}),
        "sent": False,
        "queued": False,
    }


def fixed_server_for_user(user_id: str) -> dict[str, str] | None:
    """The labeler's row in the fixed-user server roster, if they have one.

    The roster is the operator's list of one labeling server per labeler
    (``scripts/labeling_web_fixed_roster.sh``; tab-separated ``user_id``,
    ``server_port``, ``local_tunnel_port``, ``ssh_target``). It is read the way
    that script reads it.
    """

    wanted = str(user_id or "").strip()
    path = Path(os.environ.get(FIXED_ROSTER_ENV_VAR) or DEFAULT_FIXED_ROSTER).expanduser()
    if not wanted or not path.is_file():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = [field.strip() for field in line.split("\t")]
        if fields[0] != wanted or len(fields) < 2 or not fields[1].isdigit():
            continue
        local_port = fields[2] if len(fields) > 2 and fields[2].isdigit() else fields[1]
        return {
            "user_id": wanted,
            "server_port": fields[1],
            "local_port": local_port,
            "ssh_target": fields[3] if len(fields) > 3 else "",
        }
    return None


@dataclass(frozen=True)
class _LabelerConnection:
    base_url: str | None
    remote_port: str | None = None
    ssh_target: str | None = None


def _labeler_connection(user_id: str, *, base_url: str | None) -> _LabelerConnection:
    """Where this labeler connects: their own server if the roster lists one.

    With one fixed-user server per labeler there is no address that is right
    for everyone, so a labeler in the roster is always sent to their own port
    and tunnel. A configured non-local address (a shared service) is kept.
    """

    base_url = _normalize_base_url(base_url)
    row = fixed_server_for_user(user_id)
    if row is None:
        return _LabelerConnection(base_url=base_url)
    if base_url:
        try:
            host = urlparse(base_url).hostname
        except Exception:
            host = None
        if host not in {"127.0.0.1", "localhost"}:
            return _LabelerConnection(base_url=base_url)
    return _LabelerConnection(
        base_url=f"http://localhost:{row['local_port']}",
        remote_port=row["server_port"],
        ssh_target=row["ssh_target"] or None,
    )


def _labeler_queue_url(user_id: str, *, base_url: str | None = None) -> str:
    path = f"{LABELER_QUEUE_PAGE_PATH}?expected_user={quote(str(user_id or '').strip())}"
    base_url = _normalize_base_url(base_url if base_url is not None else os.environ.get(NOTIFICATION_BASE_URL_ENV_VAR))
    return f"{base_url}{path}" if base_url else path


def _fixed_user_tunnel_instruction_lines(
    user_id: str,
    *,
    base_url: str | None,
    remote_port: str | None = None,
    ssh_target: str | None = None,
) -> list[str]:
    """Tunnel steps for a local address; roster values, when given, come first."""

    base_url = _normalize_base_url(base_url)
    if not base_url:
        return []
    try:
        parsed = urlparse(base_url)
    except Exception:
        return []
    if parsed.hostname not in {"127.0.0.1", "localhost"}:
        return []
    parsed_port = parsed.port
    if remote_port:
        # The address already is this labeler's own local port.
        local_port = str(parsed_port) if parsed_port is not None else ""
    else:
        local_port = _normalize_optional_text(os.environ.get(NOTIFICATION_TUNNEL_LOCAL_PORT_ENV_VAR)) or (
            str(parsed_port) if parsed_port is not None else ""
        )
        remote_port = _normalize_optional_text(os.environ.get(NOTIFICATION_TUNNEL_REMOTE_PORT_ENV_VAR)) or local_port
    if not local_port or not remote_port:
        return []
    remote_bind_host = (
        _normalize_optional_text(os.environ.get(NOTIFICATION_TUNNEL_REMOTE_BIND_HOST_ENV_VAR)) or "127.0.0.1"
    )
    ssh_target = ssh_target or _normalize_optional_text(os.environ.get(NOTIFICATION_TUNNEL_SSH_TARGET_ENV_VAR))
    if not ssh_target:
        remote_host = _normalize_optional_text(os.environ.get(NOTIFICATION_TUNNEL_REMOTE_HOST_ENV_VAR))
        if remote_host:
            ssh_target = f"{str(user_id or '').strip()}@{remote_host}"
        else:
            ssh_target = f"{str(user_id or '').strip()}@<workstation-hostname>"
    return [
        "",
        "If you are using the temporary campus SSH-tunnel setup:",
        "",
        "1. Connect to the campus VPN if you are off campus.",
        "2. Open Terminal or PowerShell on your laptop and run:",
        "",
        f"   ssh -N -L {local_port}:{remote_bind_host}:{remote_port} {ssh_target}",
        "",
        "3. Keep that terminal open while labeling.",
        f"4. Open {base_url}{LABELER_QUEUE_PAGE_PATH} in your browser.",
    ]


def _normalize_base_url(value: object) -> str | None:
    text = str(value or "").strip().rstrip("/")
    return text or None


def _normalize_optional_text(value: object) -> str | None:
    text = str(value or "").strip()
    return text or None


def _env_truthy(value: object, *, default: bool = False) -> bool:
    if value is None:
        return default
    text = str(value).strip().lower()
    if text in {"", "0", "false", "no", "off"}:
        return False
    if text in {"1", "true", "yes", "on"}:
        return True
    return default


def _safe_file_token(value: str) -> str:
    token = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return token.strip("._") or "unknown"
