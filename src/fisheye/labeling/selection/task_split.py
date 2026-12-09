"""Split one selection into row-disjoint tasks, one per labeler."""

from __future__ import annotations

from typing import Any, Mapping, Sequence


def split_rows_into_parts(
    rows: Sequence[Mapping[str, Any]], parts: int
) -> list[list[int]]:
    """Return ``parts`` lists of positions into ``rows``; every row is in exactly one.

    Every frame of a whole swim bout stays in one part, so one labeler sees the
    complete movement. Parts are balanced in size, and each selection reason is
    dealt across the parts so no labeler gets only one kind of frame.
    """

    if type(parts) is not int or parts < 1:
        raise ValueError("parts must be a positive integer.")
    whole_bouts: dict[int, list[int]] = {}
    singles: list[int] = []
    for position, row in enumerate(rows):
        bout = row.get("swim_bout")
        if isinstance(bout, Mapping) and bout.get("phase") == "whole_bout":
            whole_bouts.setdefault(int(bout["bout_id"]), []).append(position)
        else:
            singles.append(position)
    bouts = sorted(whole_bouts.values(), key=lambda unit: (-len(unit), unit[0]))
    if parts > len(bouts) + len(singles):
        raise ValueError(
            f"Cannot make {parts} tasks from {len(bouts) + len(singles)} units "
            "(a whole bout counts as one unit)."
        )
    groups: list[list[int]] = [[] for _ in range(parts)]
    for bout in bouts:
        smallest = min(range(parts), key=lambda index: (len(groups[index]), index))
        groups[smallest].extend(bout)
    # Single frames fill each part up to an even share of the whole selection.
    total = len(rows)
    targets = [
        total // parts + (1 if index < total % parts else 0) for index in range(parts)
    ]
    # Parts that already hold a bout need fewer single frames; give the larger
    # targets to the parts that are fullest, so sizes end within one of each other.
    by_fill = sorted(range(parts), key=lambda index: (-len(groups[index]), index))
    capacity = [0] * parts
    for target, index in zip(sorted(targets, reverse=True), by_fill):
        capacity[index] = max(0, target - len(groups[index]))
    spare = len(singles) - sum(capacity)
    for index in sorted(range(parts), key=lambda index: (len(groups[index]), index)):
        if spare <= 0:
            break
        capacity[index] += 1
        spare -= 1
    dealt = [0] * parts

    def emptiest(candidates: list[int]) -> int:
        # The part that has used the smallest share of its room so far.
        return min(
            candidates, key=lambda index: (dealt[index] / capacity[index], index)
        )

    by_reason: dict[str, list[int]] = {}
    for position in singles:
        by_reason.setdefault(str(rows[position].get("reason")), []).append(position)
    for reason in sorted(by_reason):
        waiting = list(by_reason[reason])
        # First one frame of this reason to every part that has room, so no
        # labeler gets only one kind of frame; then the rest by room left.
        for index in sorted(
            range(parts), key=lambda index: (-(capacity[index] - dealt[index]), index)
        ):
            if waiting and dealt[index] < capacity[index]:
                groups[index].append(waiting.pop(0))
                dealt[index] += 1
        while waiting:
            open_parts = [
                index for index in range(parts) if dealt[index] < capacity[index]
            ]
            index = emptiest(open_parts)
            groups[index].append(waiting.pop(0))
            dealt[index] += 1
    return [sorted(group) for group in groups]


def split_task(
    task: Mapping[str, Any],
    row_groups: Sequence[Sequence[int]],
    *,
    assignees: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Return one task per row group, each limited to its rows.

    ``row_groups`` holds row numbers in the task's own store. With
    ``assignees``, part ``k`` belongs to ``assignees[k]``; the recording must
    then have no whole-recording assignment.
    """

    count = len(row_groups)
    if count < 1:
        raise ValueError("At least one row group is required.")
    flat = [int(row) for group in row_groups for row in group]
    if len(flat) != len(set(flat)) or any(not group for group in row_groups):
        raise ValueError("Row groups must be non-empty and share no row.")
    if assignees is not None and len(assignees) != count:
        raise ValueError(f"{count} tasks need {count} assignees, not {len(assignees)}.")
    tasks = []
    for index, group in enumerate(row_groups):
        part = dict(task)
        scope = dict(task.get("scope") or {})
        scope["target_roi_indices"] = sorted(int(row) for row in group)
        part["scope"] = scope
        if count > 1:
            part["task_id"] = f"{task['task_id']}-part{index + 1}of{count}"
            if task.get("title"):
                part["title"] = f"{task['title']} · part {index + 1}/{count}"
        if assignees is not None:
            part["assignee_user"] = str(assignees[index])
        tasks.append(part)
    return tasks
