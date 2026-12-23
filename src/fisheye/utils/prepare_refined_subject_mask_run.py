"""Make a new editable refined subject-mask run from a subject-mask run.

``python -m fisheye.utils.prepare_refined_subject_mask_run STORE --subject-run SEED --refined-run RUN``

A thin command over ``fisheye.tune.refined_subject_mask_review.prepare_refined_subject_run``
for the ``editable_run`` step of the ``subject_mask_seed`` chain (design:
docs/design/2026-12-20-sam3-mask-seeds/README.md), where every step is one
command. It decides nothing the function does not: it refuses a store or
source run that is absent and a destination that exists (the function would
otherwise open an existing run for editing), then calls the function, which
writes ``refined_subject_masks_runs/<RUN>`` with every component ``pending``
and, for a mask seed, the seed's per-row ``seed_valid``.

The new run does not become ``latest`` of ``refined_subject_masks_runs`` when
the store already has a refined subject-mask run with any approved component
(review finding S8): readers that follow ``latest`` keep reading the
reviewed run, not a pending seed. On a store with no approved component it
becomes ``latest`` as every editable run made by ``prepare_refined_subject_run``
does. The summary says which (``took_latest``).

The store is opened with unconsolidated metadata for the write, as the
``seed`` step opens it. If the store root carries consolidated metadata, it
is re-consolidated as the last step and the consolidated view is checked to
show the completed run (``publish_consolidated_run_view``, shared with the
``seed`` step).

Exit codes: 0 written, 65 refused, 1 failed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

EXIT_DONE = 0
EXIT_FAILED = 1
EXIT_REFUSED = 65
STAGE = "refined_subject_masks_runs"


class PrepareRefused(ValueError):
    """Deterministic refusal (exit 65)."""


def prepare_refined_subject_mask_run(
    store: Path | str,
    *,
    subject_run: str,
    refined_run: str,
    components: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Write ``refined_subject_masks_runs/<refined_run>``; return a summary."""

    from ..segmentation.seed_subject_masks_promptable import publish_consolidated_run_view
    from ..shared.zarr_helpers import open_zarr_group_direct
    from ..shared.zarr_run_completion import RUN_COMPLETION_STATUS_ATTR, RUN_STATUS_COMPLETE
    from ..tune.refined_subject_mask_review import prepare_refined_subject_run

    store = Path(store)
    if not (store / "zarr.json").is_file():
        raise PrepareRefused(f"store is absent: {store}")
    if not (store / "subject_mask_runs" / str(subject_run) / "zarr.json").is_file():
        raise PrepareRefused(f"source run is absent: subject_mask_runs/{subject_run}")
    destination = store / STAGE / str(refined_run)
    if destination.exists():
        raise PrepareRefused(f"destination exists: {destination}")

    root = open_zarr_group_direct(store, mode="r+")
    parent = root.get(STAGE)
    if parent is not None and str(refined_run) in parent:
        raise PrepareRefused(f"destination exists: {STAGE}/{refined_run}")
    approved = approved_refined_components(root)
    _source, refined = prepare_refined_subject_run(
        root,
        subject_run=str(subject_run),
        refined_run=str(refined_run),
        components=list(components) if components else None,
        publish_latest=not approved,
    )
    status = refined.group.attrs.get(RUN_COMPLETION_STATUS_ATTR)
    if status != RUN_STATUS_COMPLETE:
        raise RuntimeError(f"{STAGE}/{refined_run} was not completed ({status!r})")
    publish_consolidated_run_view(store, stage=STAGE, run_name=str(refined_run))
    attrs = refined.group.attrs
    return {
        "refined_run": str(refined_run),
        "subject_run": str(subject_run),
        "components": list(refined.component_names),
        "rows": int(refined.group["masks_roi"].shape[0]),
        "seed_validity": dict(attrs["seed_validity"]) if "seed_validity" in attrs else None,
        "took_latest": not approved,
        "approved_components_elsewhere": approved,
    }


def approved_refined_components(root: Any) -> list[str]:
    """``run/component`` for every approved component of an existing refined subject-mask run."""

    parent = root.get(STAGE)
    found: list[str] = []
    if parent is None:
        return found
    for run_name in sorted(parent.group_keys()):
        reviews = parent[run_name].attrs.get("component_review_statuses")
        if not isinstance(reviews, Mapping):
            continue
        for component, payload in sorted(reviews.items()):
            if isinstance(payload, Mapping) and str(payload.get("state") or "").strip().lower() == "approved":
                found.append(f"{run_name}/{component}")
    return found


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("store", type=Path)
    parser.add_argument("--subject-run", required=True, help="source subject_mask_runs/<run>")
    parser.add_argument("--refined-run", required=True, help="new refined_subject_masks_runs/<run>")
    parser.add_argument("--component", action="append", default=None,
                        help="limit to this component (repeatable); default: every source component")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(list(sys.argv[1:] if argv is None else argv))
    try:
        summary = prepare_refined_subject_mask_run(
            args.store,
            subject_run=args.subject_run,
            refined_run=args.refined_run,
            components=args.component,
        )
    except PrepareRefused as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    print(json.dumps(summary, sort_keys=True))
    return EXIT_DONE


if __name__ == "__main__":
    sys.exit(main())
