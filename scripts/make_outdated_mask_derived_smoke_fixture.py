#!/usr/bin/env python3
"""SMOKE FIXTURE ONLY: make an outdated mask-derived keypoint version in a scratch copy.

Not a pipeline step. For walking the labeling app's mask re-approval path on a
spare server: outdated notice, re-approval task, rows revisited, re-approve,
export accepted, ordinary Approve showing the notice.

On a SCRATCH COPY of a training store this:

1. builds a mask-head native tail version (``native_mask_tail_review
   --head-source masks``) from ``--mask-run``, published into the copy;
2. approves it (a fixture shortcut, recorded as reviewer
   ``smoke-fixture:<user>``; ``--leave-unapproved`` skips this, and then the
   Apply opens no re-approval task because only an approved version can be
   re-approved), and adds that version's review tasks, and one subject-mask task for
   ``--channel``, to the scratch labeling store ``--labeling-store``;
3. corrects the ``--channel`` mask (a derivation channel) on ``--rows``
   through the labeling app's own mask Save and Apply routes, on an
   in-process loopback server bound to an ephemeral port that this script
   stops before it exits. The Apply's refused tail refresh opens the
   re-approval task in the same store.

It refuses a path under the live recordings tree or /nvme1, refuses the
default (live) labeling store, and refuses to run unless
``PALETTE_DISABLE_REGISTRY_WRITES=1`` and ``PALETTE_REGISTRY_PATH`` names a
file that does not exist. Prints a JSON summary.

    PALETTE_DISABLE_REGISTRY_WRITES=1 PALETTE_REGISTRY_PATH=/tmp/none.sqlite \\
      scripts/py scripts/make_outdated_mask_derived_smoke_fixture.py \\
      /scratch/copy_training.zarr --mask-run MASKS --version reapproval-smoke-1 \\
      --labeling-store /scratch/spare_port.sqlite --user alice
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np

FORBIDDEN_ROOTS = (
    Path("/groups/johnson/johnsonlab/jeremy/recordings"),
    Path("/nvme1"),
)


class SmokeFixtureRefused(RuntimeError):
    """The fixture refuses to run on these inputs."""


def _under(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def check_scratch_inputs(archive: Path, labeling_store: Path, environ=None) -> None:
    """Refuse anything but a scratch archive, a scratch store and a registry-less environment."""
    from fisheye.labeling.assignment_store import DEFAULT_STORE_PATH
    from fisheye.registry.write_policy import registry_writes_disabled

    env = os.environ if environ is None else environ
    resolved = Path(archive).expanduser().resolve()
    for root in FORBIDDEN_ROOTS:
        if _under(resolved, root) or _under(Path(archive).expanduser().absolute(), root):
            raise SmokeFixtureRefused(
                f"{archive} is under {root}; run this only on a scratch copy of a training store."
            )
    if not resolved.is_dir():
        raise SmokeFixtureRefused(f"{archive} is not a Zarr directory.")
    live_store = Path(DEFAULT_STORE_PATH).expanduser().resolve()
    if Path(labeling_store).expanduser().resolve() == live_store:
        raise SmokeFixtureRefused(f"{labeling_store} is the live labeling store; use a scratch store.")
    if not registry_writes_disabled(env):
        raise SmokeFixtureRefused("Set PALETTE_DISABLE_REGISTRY_WRITES=1.")
    registry = str(env.get("PALETTE_REGISTRY_PATH") or "").strip()
    if not registry or Path(registry).expanduser().exists():
        raise SmokeFixtureRefused(
            "Set PALETTE_REGISTRY_PATH to a file that does not exist, so no registry is opened."
        )


def corrected(mask: np.ndarray) -> np.ndarray:
    """A visible correction: the mask grown by one pixel (4-neighbourhood)."""
    values = np.asarray(mask) > 0
    if not values.any():
        values = values.copy()
        values[values.shape[0] // 2, values.shape[1] // 2] = True
        return values.astype(np.uint8)
    grown = values.copy()
    grown[1:, :] |= values[:-1, :]
    grown[:-1, :] |= values[1:, :]
    grown[:, 1:] |= values[:, :-1]
    grown[:, :-1] |= values[:, 1:]
    return grown.astype(np.uint8)


def _request(base: str, route: str, payload=None):
    import urllib.error
    import urllib.request

    req = urllib.request.Request(
        base + route,
        data=json.dumps(payload).encode() if payload is not None else None,
        headers={"Content-Type": "application/json"},
        method="POST" if payload is not None else "GET",
    )
    try:
        response = urllib.request.urlopen(req, timeout=600)
    except urllib.error.HTTPError as exc:
        response = exc
    with response:
        body = json.loads(response.read())
    if response.status != 200:
        raise RuntimeError(f"{route} returned {response.status}: {body}")
    return body


def _ensure_task(store, task: dict, *, user: str) -> None:
    if store.get_task(task["task_id"]) is not None:
        raise SmokeFixtureRefused(f"Task {task['task_id']} already exists; use a fresh --version.")
    assignment = store.get_assignment(task["recording_id"]) or {}
    if str(assignment.get("status") or "") == "active":
        if str(assignment.get("assignee_user") or "") != user:
            raise SmokeFixtureRefused(
                f"Recording {task['recording_id']} is assigned to "
                f"{assignment.get('assignee_user')} in this store, not {user}."
            )
        store.upsert_task(**task, actor_user=user)
    else:
        store.upsert_task(**task, actor_user=user, task_assignee_user=user)


def apply_mask_correction(store, *, archive: Path, task_id: str, user: str, rows, channel_mask):
    """Save and Apply ``channel_mask(row)`` on ``rows`` through the app's mask routes."""
    from fisheye.labeling import web
    from fisheye.labeling.web_responses import raw_array_payload

    config = web.ServerConfig(
        store_path=store.path, host="127.0.0.1", port=0, fixed_user=user,
        auth_header="X-Forwarded-User", session_ttl_seconds=600,
    )
    state = web.ServerState(store=store, config=config)
    lease = store.create_session(task_id=task_id, user=user, ttl_seconds=600)
    server = ThreadingHTTPServer(("127.0.0.1", 0), web._make_handler(state))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    route = f"/api/sessions/{lease.session_id}/subject-mask"
    try:
        host, port = server.server_address
        base = f"http://{host}:{port}"
        token = None
        for row in rows:
            nav = _request(base, route + "/nav", {"position": int(row)})
            current = _request(base, route + "/roi/current")
            if int(current["roi_idx"]) != int(row):
                raise RuntimeError(f"Mask task row {row} is not position {row}.")
            saved = _request(base, route + "/save", {
                "mask": raw_array_payload(channel_mask(int(row))),
                "target_token": nav["state"]["target_token"],
            })
            token = saved["state"]["target_token"]
        applied = _request(base, route + "/apply", {
            "apply_id": f"reapproval-smoke-{task_id}", "target_token": token,
        })
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        store.close_session(session_id=lease.session_id, user=user)
    return applied


def make_fixture(
    *, archive, mask_run, version, labeling_store, user, channel="swim_bladder",
    rows=(0, 1), scratch_root=None, approve=True, environ=None,
) -> dict:
    archive = Path(archive).expanduser()
    labeling_store = Path(labeling_store).expanduser()
    check_scratch_inputs(archive, labeling_store, environ)
    archive = archive.resolve()

    import zarr

    from fisheye.labeling.assignment_store import LabelingStore
    from fisheye.training import native_mask_tail_review as native
    from fisheye.training.mask_derivation_currency import (
        DERIVATION_CHANNELS,
        check_mask_derivation,
    )
    from fisheye.shared.recovered_training_review_contract import NATIVE_HEAD_SOURCE_MASKS

    if channel not in DERIVATION_CHANNELS[NATIVE_HEAD_SOURCE_MASKS]:
        raise SmokeFixtureRefused(f"{channel} is not a derivation channel of a mask-head version.")
    result = native.generate_native_mask_review(
        archive=archive, mask_run=mask_run, version=version, head_source="masks",
        apply=True, scratch_root=Path(scratch_root or archive.parent),
    )
    pose_run = result["paths"]["pose_edit"].split("/")[1]
    mask_edit = result["paths"]["mask_edit"]
    mask_name = mask_edit.split("/")[1]
    root = zarr.open_group(str(archive), mode="r", use_consolidated=False)
    group = root[mask_edit]
    labels = list(group.attrs["mask_labels"])
    index = labels.index(channel)
    total = int(group["masks_roi"].shape[0])
    rows = sorted({int(row) for row in rows})
    if not rows or rows[0] < 0 or rows[-1] >= total:
        raise SmokeFixtureRefused(f"--rows must name rows inside 0..{total - 1}.")
    if approve:
        from fisheye.tune import keypoint_review_backend as editor

        session = editor.resolve_review_session(str(archive), refined_run=pose_run, include_all=True)
        editor.apply_review_status(
            session, state="approved", method="manual", intended_use="training",
            reviewer=f"smoke-fixture:{user}", notes="scratch smoke fixture; not a review",
        )

    store = LabelingStore(labeling_store)
    store.initialize()
    if store.get_labeling_user(user) is None:
        store.upsert_labeling_user(user_id=user, status="active")
    for task in result["tasks"]:
        _ensure_task(store, dict(task), user=user)
    recording_id = result["recording_id"]
    mask_task_id = f"{recording_id}-reapproval-smoke-mask-{version}"
    _ensure_task(store, {
        "task_id": mask_task_id,
        "recording_id": recording_id,
        "workflow_kind": "subject_mask_component",
        "dataset_id": f"{recording_id}:native_mask_tail:{version}",
        "zarr_use": "training",
        "stage_group": "refined_subject_masks_runs",
        "run_name": mask_name,
        "component_name": channel,
        "title": f"SMOKE FIXTURE: correct {channel} on rows {rows}",
        "scope": {"zarr_path": str(archive), "refined_run": mask_name, "component_name": channel},
    }, user=user)
    applied = apply_mask_correction(
        store, archive=archive, task_id=mask_task_id, user=user, rows=rows,
        channel_mask=lambda row: corrected(group["masks_roi"][row, index]),
    )
    check = check_mask_derivation(
        zarr.open_group(str(archive), mode="r", use_consolidated=False), pose_run
    )
    summary = {
        "archive": str(archive),
        "labeling_store": str(labeling_store),
        "version": version,
        "keypoint_run": f"refined_keypoints_runs/{pose_run}",
        "mask_run": mask_edit,
        "corrected_channel": channel,
        "corrected_rows": rows,
        "approved_by_fixture": bool(approve),
        "mask_derivation": check.as_dict(),
        "apply_result": {
            key: applied["result"].get(key)
            for key in ("tail_refresh_status", "tail_refresh_mask_revision", "tail_refresh_tasks")
        },
        "keypoint_tasks": [t["task_id"] for t in result["tasks"] if t["workflow_kind"] == "keypoints"],
    }
    store.close()
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("archive", type=Path, help="SCRATCH COPY of a training store")
    parser.add_argument("--mask-run", required=True, help="approved refined_subject_masks_runs run")
    parser.add_argument("--version", required=True, help="fresh native annotation version name")
    parser.add_argument("--labeling-store", type=Path, required=True, help="scratch labeling store")
    parser.add_argument("--user", required=True, help="labeler who makes the mask correction")
    parser.add_argument("--channel", default="swim_bladder")
    parser.add_argument("--rows", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--scratch-root", type=Path)
    parser.add_argument("--leave-unapproved", action="store_true",
                        help="do not approve the new version before the correction; the Apply then "
                        "opens no re-approval task (only approved versions can be re-approved)")
    args = parser.parse_args(argv)
    try:
        summary = make_fixture(
            archive=args.archive, mask_run=args.mask_run, version=args.version,
            labeling_store=args.labeling_store, user=args.user, channel=args.channel,
            rows=args.rows, scratch_root=args.scratch_root, approve=not args.leave_unapproved,
        )
    except SmokeFixtureRefused as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
