"""Measure, on a seed run, the quantities the eyes-both / rostral-caudal seed rules decide on.

``python -m fisheye.segmentation.measure_seed_rule_parameters STORE --seed-run RUN [--json]``

Design: docs/design/2026-12-25-mask-seed-recipe-eyes-rostral-caudal/README.md
("Choosing the parameters for a campaign").

The rule numbers of ``sam3_text_prompts_eyes_rostral_caudal_v1`` (the rostral
and caudal distance windows, the minimum gap, the eye area ratio limit, the
eye separation range) are seeding parameters. Their defaults were fitted to
one recording of one fish; another camera, species or age needs its own. A
seed run of that recipe stores what the rules measured, for the rows they
refused too. This command reads one such run and prints, for an operator
choosing the parameters of the next campaign:

- the distribution (count, percentiles, a coarse histogram) of
  - d, the distance of every swim bladder instance from the eye midpoint in
    eye separations (``metrics/swim_bladder_instance_distance``; rows with a
    valid ``eyes_both`` and one or two instances, named or refused);
  - the eye area ratio, larger over smaller, and the eye separation over
    sqrt(body area) (``metrics/eye_pair_area_ratio``,
    ``metrics/eye_pair_separation_over_sqrt_body_area``; every row with
    exactly two eye instances inside the body, accepted or refused);
- how many values lie inside the run's own parameters;
- how many rows each rule refused, per component.

It only reads: the store is opened read-only with unconsolidated metadata
and nothing is written anywhere. It does not validate the run
(``subject_mask_seed_validation.validate_subject_mask_seed_run`` does).

What it cannot show: d for a row whose eyes were refused (there is no eye
reference to measure from), so choose the eye parameters first, seed again,
then read d. One recording is one fish: measure on several stores.

Exit codes: 0 printed, 65 refused (not a store, no such run, not a run of
this layout).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np

from .promptable_mask_prompt_recipes import LAYOUT_EYES_ROSTRAL_CAUDAL
from .seed_eyes_rostral_caudal import (
    EYE_PAIR_AREA_RATIO_METRIC,
    EYE_PAIR_SEPARATION_RATIO_METRIC,
    EYES,
    INSTANCE_DISTANCE_METRIC,
    in_window,
)
from .subject_mask_seed_validation import SEED_MODEL_BINDING_ATTR, SEED_REASON_ARRAY, SEED_REASON_LABELS

EXIT_DONE = 0
EXIT_REFUSED = 65
PERCENTILES = (0, 1, 5, 25, 50, 75, 95, 99, 100)
# Coarse histogram bin edges (first edge, last edge, width); values beyond the
# last edge are counted in one overflow bin, values below the first in one underflow bin.
HISTOGRAMS = {
    "swim_bladder_instance_distance": (0.0, 8.0, 0.25),
    "eye_pair_area_ratio": (1.0, 3.0, 0.1),
    "eye_pair_separation_over_sqrt_body_area": (0.0, 0.6, 0.02),
}


class MeasureRefused(ValueError):
    """Deterministic refusal (exit 65)."""


def distribution(values: np.ndarray, *, first: float, last: float, width: float) -> dict[str, Any]:
    """Count, percentiles and a coarse histogram of the finite values."""

    values = np.asarray(values, dtype=np.float64).reshape(-1)
    values = values[np.isfinite(values)]
    edges = np.round(np.arange(first, last + width / 2.0, width), 10)
    counts = np.histogram(values, bins=edges)[0] if values.size else np.zeros(edges.size - 1, dtype=int)
    return {
        "count": int(values.size),
        "percentiles": {str(q): (float(np.percentile(values, q)) if values.size else None) for q in PERCENTILES},
        "histogram": {
            "bin_edges": [float(edge) for edge in edges],
            "counts": [int(count) for count in counts],
            "below_first_edge": int(np.count_nonzero(values < edges[0])),
            "above_last_edge": int(np.count_nonzero(values > edges[-1])),
        },
    }


def measure_seed_rule_parameters(store: Path | str, *, seed_run: str) -> dict[str, Any]:
    """The measurements of ``subject_mask_runs/<seed_run>``; reads only. Raises ``MeasureRefused``."""

    from ..shared.zarr_helpers import open_zarr_group_direct

    store = Path(store)
    if not (store / "zarr.json").is_file():
        raise MeasureRefused(f"store is absent: {store}")
    root = open_zarr_group_direct(store, mode="r")
    try:
        run = root["subject_mask_runs"][str(seed_run)]
    except KeyError:
        raise MeasureRefused(f"seed run is absent: subject_mask_runs/{seed_run}") from None
    attrs = dict(run.attrs)
    binding = attrs.get(SEED_MODEL_BINDING_ATTR)
    rules = binding.get("seed_rules") if isinstance(binding, Mapping) else None
    parameters = binding.get("seed_rule_parameters") if isinstance(binding, Mapping) else None
    if (not isinstance(rules, Mapping) or rules.get("layout") != LAYOUT_EYES_ROSTRAL_CAUDAL
            or not isinstance(parameters, Mapping)):
        raise MeasureRefused(
            f"subject_mask_runs/{seed_run} is not a seed run of layout {LAYOUT_EYES_ROSTRAL_CAUDAL!r} "
            "with recorded seed rule parameters: there is nothing of these rules to measure")
    metrics = run.get("metrics")
    names = (INSTANCE_DISTANCE_METRIC, EYE_PAIR_AREA_RATIO_METRIC, EYE_PAIR_SEPARATION_RATIO_METRIC)
    missing = [name for name in names if metrics is None or name not in metrics]
    if missing or SEED_REASON_ARRAY not in run:
        raise MeasureRefused(f"subject_mask_runs/{seed_run} lacks {missing or [SEED_REASON_ARRAY]}")
    distance = np.asarray(metrics[INSTANCE_DISTANCE_METRIC][:], dtype=np.float64)
    area_ratio = np.asarray(metrics[EYE_PAIR_AREA_RATIO_METRIC][:], dtype=np.float64)
    separation_ratio = np.asarray(metrics[EYE_PAIR_SEPARATION_RATIO_METRIC][:], dtype=np.float64)
    reasons = np.asarray(run[SEED_REASON_ARRAY][:])
    labels = [str(item) for item in attrs.get("mask_labels") or []]
    parameters = {str(key): float(value) for key, value in parameters.items()}
    rostral = (parameters["rostral_distance_min"], parameters["rostral_distance_max"])
    caudal = (parameters["caudal_distance_min"], parameters["caudal_distance_max"])
    separation = (parameters["eye_separation_over_sqrt_body_area_min"],
                  parameters["eye_separation_over_sqrt_body_area_max"])
    d = distance[np.isfinite(distance)]
    in_rostral = int(sum(in_window(value, rostral) for value in d))
    in_caudal = int(sum(in_window(value, caudal) for value in d))
    ratios = area_ratio[np.isfinite(area_ratio)]
    separations = separation_ratio[np.isfinite(separation_ratio)]
    pair = np.isfinite(distance).all(axis=1)
    return {
        "store": str(store),
        "seed_run": str(seed_run),
        "rows": int(reasons.shape[0]),
        "seed_recipe_id": binding.get("seed_recipe_id", binding.get("prompt_recipe_id")),
        "seed_rule_parameters": parameters,
        "seed_rule_parameter_defaults": dict(rules.get("default_parameters") or {}),
        "swim_bladder_instance_distance": {
            "what": "d of every swim bladder instance on rows with a valid eyes_both, named or refused",
            **distribution(distance, **_bins("swim_bladder_instance_distance")),
            "in_rostral_window": in_rostral,
            "in_caudal_window": in_caudal,
            "in_neither_window": int(d.size - in_rostral - in_caudal),
            "rows_with_two_instances": int(pair.sum()),
            "two_instance_gap": distribution(distance[pair, 1] - distance[pair, 0],
                                             **_bins("swim_bladder_instance_distance")),
        },
        "eye_pair_area_ratio": {
            "what": "larger eye instance area over the smaller, rows with exactly two eye instances in the body",
            **distribution(area_ratio, **_bins("eye_pair_area_ratio")),
            "within_limit": int(np.count_nonzero(ratios <= parameters["eyes_area_ratio_max"])),
        },
        "eye_pair_separation_over_sqrt_body_area": {
            "what": "eye centroid separation over sqrt(body area px), rows with exactly two eye instances in the body",
            **distribution(separation_ratio, **_bins("eye_pair_separation_over_sqrt_body_area")),
            "within_range": int(sum(in_window(value, separation) for value in separations)),
        },
        "eyes_both_valid_rows": int(np.count_nonzero(reasons[:, EYES] == 0)),
        "rows_refused_by_reason": {
            label: {SEED_REASON_LABELS.get(int(code), str(int(code))): int(count)
                    for code, count in zip(*np.unique(reasons[:, index], return_counts=True))}
            for index, label in enumerate(labels)
        },
    }


def _bins(name: str) -> dict[str, float]:
    first, last, width = HISTOGRAMS[name]
    return {"first": first, "last": last, "width": width}


def format_report(report: Mapping[str, Any]) -> str:
    """The measurements as text: one block per quantity, then the refusals."""

    lines = [f"{report['store']}  subject_mask_runs/{report['seed_run']}  ({report['rows']} rows, "
             f"recipe {report['seed_recipe_id']})", "seed rule parameters (this run / recipe default):"]
    defaults = report["seed_rule_parameter_defaults"]
    for name, value in sorted(report["seed_rule_parameters"].items()):
        lines.append(f"  {name} = {value}  (default {defaults.get(name)})")
    for name in ("swim_bladder_instance_distance", "eye_pair_area_ratio", "eye_pair_separation_over_sqrt_body_area"):
        block = report[name]
        lines += ["", f"{name}: {block['what']}", f"  count {block['count']}"]
        lines.append("  percentiles " + "  ".join(
            f"p{q}={'-' if value is None else format(value, '.3f')}" for q, value in block["percentiles"].items()))
        for key in ("in_rostral_window", "in_caudal_window", "in_neither_window", "rows_with_two_instances",
                    "within_limit", "within_range"):
            if key in block:
                lines.append(f"  {key} {block[key]}")
        histogram = block["histogram"]
        edges, counts = histogram["bin_edges"], histogram["counts"]
        peak = max(counts) if counts and max(counts) else 1
        if histogram["below_first_edge"]:
            lines.append(f"  below {edges[0]:g}: {histogram['below_first_edge']}")
        for low, high, count in zip(edges[:-1], edges[1:], counts):
            if count:
                lines.append(f"  [{low:5.2f}, {high:5.2f})  {count:6d}  {'#' * max(1, round(40 * count / peak))}")
        if histogram["above_last_edge"]:
            lines.append(f"  above {edges[-1]:g}: {histogram['above_last_edge']}")
    gap = report["swim_bladder_instance_distance"]["two_instance_gap"]
    lines += ["", "gap between the two instances of a row (farther d minus nearer d): count "
              f"{gap['count']}, min {_text(gap['percentiles']['0'])}, median {_text(gap['percentiles']['50'])}"]
    lines += ["", f"eyes_both valid on {report['eyes_both_valid_rows']} of {report['rows']} rows",
              "rows by reason, per component:"]
    for label, counts in report["rows_refused_by_reason"].items():
        lines.append(f"  {label}: " + ", ".join(f"{reason} {count}" for reason, count in counts.items()))
    return "\n".join(lines)


def _text(value: float | None) -> str:
    return "-" if value is None else format(value, ".3f")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("store", type=Path)
    parser.add_argument("--seed-run", required=True, help="subject_mask_runs/<name> to read")
    parser.add_argument("--json", action="store_true", help="print the measurements as JSON")
    args = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    try:
        report = measure_seed_rule_parameters(args.store, seed_run=args.seed_run)
    except MeasureRefused as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    print(json.dumps(report, indent=2, sort_keys=True) if args.json else format_report(report))
    return EXIT_DONE


if __name__ == "__main__":
    sys.exit(main())
