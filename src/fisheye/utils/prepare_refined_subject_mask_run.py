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
from typing import Any, Sequence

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
    _source, refined = prepare_refined_subject_run(
        root,
        subject_run=str(subject_run),
        refined_run=str(refined_run),
        components=list(components) if components else None,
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
    }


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
