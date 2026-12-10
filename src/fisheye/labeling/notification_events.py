"""Notification event helpers for Palette web labeling."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

from .notifications import (
    LabelingNotificationConfig,
    send_assignment_available_notification,
)


def _request_truthy(value: object) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def _notification_config_from_values(
    *,
    mode: str | None = None,
    base_url: str | None = None,
) -> LabelingNotificationConfig:
    normalized_mode = str(mode or "").strip() or None
    normalized_base_url = str(base_url or "").strip().rstrip("/") or None
    return LabelingNotificationConfig.from_env(
        mode=normalized_mode,
        base_url=normalized_base_url,
    )


def _notification_event_type(result: Mapping[str, object], *, prefix: str) -> str:
    status = str(result.get("status") or "unknown").strip().lower() or "unknown"
    return f"{prefix}_{status}"


def _notification_exception_result(
    *,
    kind: str,
    to_user: str,
    exc: Exception,
) -> dict[str, object]:
    return {
        "ok": False,
        "schema": "palette.web_labeling_notification_result.v1",
        "notification_id": None,
        "status": "failed",
        "transport": "unknown",
        "kind": kind,
        "to_user": to_user,
        "reason": "notification_exception",
        "details": str(exc),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "sent": False,
        "queued": False,
    }


def task_assignee_groups(
    rows: Sequence[Mapping[str, object]],
) -> list[dict[str, Any]]:
    """Per-task assignees of a manifest, grouped as (labeler, recording).

    A labeler gets one message per recording however many of its tasks are
    theirs. Rows without a per-task assignee are left out: those tasks reach
    their labeler through the recording assignment, which has its own
    notification (``assign --notify``).
    """

    groups: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        user = str(row.get("assignee_user") or "").strip()
        recording_id = str(row.get("recording_id") or "").strip()
        if not user or not recording_id:
            continue
        group = groups.setdefault(
            (user, recording_id),
            {"assignee_user": user, "recording_id": recording_id, "task_ids": []},
        )
        group["task_ids"].append(str(row.get("task_id") or ""))
    return list(groups.values())


def notify_task_assignees(
    store: Any,
    rows: Sequence[Mapping[str, object]],
    *,
    actor_user: str | None,
    mode: str | None = None,
    base_url: str | None = None,
) -> list[dict[str, object]]:
    """Send the dataset-available notification to each per-task assignee.

    This is the same message, through the same delivery and with the same
    ``assignment_notification_*`` event, as a recording assignment sends. It
    adds no message type: a labeler given tasks on a shared recording is told
    the way a labeler given a whole recording is.
    """

    results: list[dict[str, object]] = []
    for group in task_assignee_groups(rows):
        user = group["assignee_user"]
        recording_id = group["recording_id"]
        count = len(group["task_ids"])
        assignment = {
            "recording_id": recording_id,
            "assignee_user": user,
            "status": "active",
            "notes": (
                "1 labeling task on this recording is assigned to you."
                if count == 1
                else f"{count} labeling tasks on this recording are assigned to you."
            ),
        }
        try:
            result = send_assignment_available_notification(
                user=store.get_labeling_user(user),
                assignment=assignment,
                actor_user=actor_user,
                config=_notification_config_from_values(mode=mode, base_url=base_url),
            )
        except Exception as exc:
            result = _notification_exception_result(
                kind="assignment_available", to_user=user, exc=exc
            )
        result = {**result, "task_ids": list(group["task_ids"])}
        store.record_assignment_event(
            recording_id=recording_id,
            actor_user=actor_user,
            event_type=_notification_event_type(
                result, prefix="assignment_notification"
            ),
            after=result,
        )
        results.append(result)
    return results
