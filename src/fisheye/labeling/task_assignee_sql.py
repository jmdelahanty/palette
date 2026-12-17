"""The one SQL definition of who a labeling task belongs to.

A task normally belongs to the one labeler its recording is assigned to. A
task with its own ``task_assignee_user`` belongs to that labeler instead, which
is how several labelers share one recording. Every query that reports or
filters on a task's labeler uses these expressions, with the task aliased ``t``
and the recording assignment aliased ``a``.

This module imports nothing from the labeling package, so the store, the
read-only admin views and peer review can all use it.
"""

from __future__ import annotations

import sqlite3

TASK_ASSIGNEE_SQL = "COALESCE(t.task_assignee_user, a.assignee_user)"
TASK_ASSIGNMENT_STATUS_SQL = (
    "CASE WHEN t.task_assignee_user IS NOT NULL THEN 'active' ELSE a.status END"
)
TASK_ASSIGNEE_COLUMNS_SQL = (
    f"{TASK_ASSIGNEE_SQL} AS assignee_user, "
    f"{TASK_ASSIGNMENT_STATUS_SQL} AS assignment_status"
)


def _has_task_assignee_column(conn: sqlite3.Connection) -> bool:
    return any(
        str(row[1]) == "task_assignee_user"
        for row in conn.execute("PRAGMA table_info(labeling_tasks);")
    )


def task_assignee_sql(conn: sqlite3.Connection) -> str:
    """``TASK_ASSIGNEE_SQL`` for a connection that may be read-only.

    A read-only reader can open a store that no newer code has initialized yet,
    where ``task_assignee_user`` does not exist. There every task belongs to
    its recording's assignee.
    """

    return TASK_ASSIGNEE_SQL if _has_task_assignee_column(conn) else "a.assignee_user"


def task_assignment_status_sql(conn: sqlite3.Connection) -> str:
    """``TASK_ASSIGNMENT_STATUS_SQL``, tolerant of a store without the column."""

    return TASK_ASSIGNMENT_STATUS_SQL if _has_task_assignee_column(conn) else "a.status"
