#!/usr/bin/env python3
"""Ratchet keypoint review flags onto one vocabulary and one writer.

Three rules over ``src/fisheye``:

1. Only ``fisheye.shared.keypoint_review_state`` writes the
   ``keypoint_review_status`` attribute or the ``keypoint_review_status_latest``
   slot (``attrs[...] = ...``, ``attrs.update({...})``,
   ``attrs.setdefault(...)``). Any other write fails. The slot goes through
   ``record_keypoint_review_status_latest``, which never sets it in a
   training zarr.
2. ``training_eligible`` is a retired row flag; rows are gated by
   ``usable_keypoints``. Existing uses are listed in the baseline, which may
   only shrink. A new use fails.
3. A literal list, tuple or set that spells out review states (it holds
   ``"approved"`` and one of ``"needs_review"``, ``"pending"``,
   ``"rejected"``) is a copy of the vocabulary. Existing copies are in the
   baseline; a new copy fails. Import ``KEYPOINT_REVIEW_STATES`` instead.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sys


BASELINE_SCHEMA_VERSION = 1
DEFAULT_SOURCE_ROOT = Path("src/fisheye")
DEFAULT_BASELINE = Path(__file__).with_name(
    "keypoint_review_vocabulary_ratchet_baseline.json"
)
CANONICAL_OWNER = "src/fisheye/shared/keypoint_review_state.py"
STATUS_ATTR = "keypoint_review_status"
STATUS_LATEST_ATTR = "keypoint_review_status_latest"
OWNED_ATTRS = frozenset({STATUS_ATTR, STATUS_LATEST_ATTR})
RETIRED_ROW_FLAGS = frozenset({"training_eligible"})
VOCABULARY_ANCHOR = "approved"
VOCABULARY_PARTNERS = frozenset({"needs_review", "pending", "rejected"})
CATEGORIES = ("retired_row_flag", "vocabulary_copy")


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Finding:
    category: str
    key: str
    relative_path: str
    symbol: str
    line: int


@dataclass(frozen=True)
class ForbiddenWrite:
    relative_path: str
    symbol: str
    line: int


def _literal(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _is_attrs_expression(node: ast.AST) -> bool:
    if isinstance(node, ast.Name):
        return node.id == "attrs" or node.id.endswith("_attrs")
    return isinstance(node, ast.Attribute) and node.attr == "attrs"


def _dict_has_status_key(node: ast.AST) -> bool:
    return isinstance(node, ast.Dict) and any(
        _literal(key) in OWNED_ATTRS for key in node.keys
    )


class _Visitor(ast.NodeVisitor):
    def __init__(self, *, relative_path: str) -> None:
        self.relative_path = relative_path
        self.is_owner = relative_path == CANONICAL_OWNER
        self.symbol_stack: list[str] = []
        self.findings: list[Finding] = []
        self.forbidden: list[ForbiddenWrite] = []

    @property
    def _symbol(self) -> str:
        return ".".join(self.symbol_stack) or "<module>"

    def _record(self, category: str, node: ast.AST, fingerprint: str) -> None:
        if self.is_owner:
            return
        digest = sha256(fingerprint.encode("utf-8")).hexdigest()[:20]
        self.findings.append(
            Finding(
                category=category,
                key=f"{self.relative_path}::{self._symbol}::{digest}",
                relative_path=self.relative_path,
                symbol=self._symbol,
                line=int(getattr(node, "lineno", 0)),
            )
        )

    def _forbid(self, node: ast.AST) -> None:
        if self.is_owner:
            return
        self.forbidden.append(
            ForbiddenWrite(
                relative_path=self.relative_path,
                symbol=self._symbol,
                line=int(getattr(node, "lineno", 0)),
            )
        )

    def _visit_scope(self, node: ast.AST, name: str) -> None:
        self.symbol_stack.append(name)
        try:
            self.generic_visit(node)
        finally:
            self.symbol_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_scope(node, node.name)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_scope(node, node.name)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._visit_scope(node, node.name)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if (
            isinstance(node.ctx, ast.Store)
            and _is_attrs_expression(node.value)
            and _literal(node.slice) in OWNED_ATTRS
        ):
            self._forbid(node)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if isinstance(func, ast.Attribute) and _is_attrs_expression(func.value):
            if func.attr in {"update", "put"} and any(
                _dict_has_status_key(arg) for arg in node.args
            ):
                self._forbid(node)
            if func.attr == "update" and any(
                keyword.arg in OWNED_ATTRS for keyword in node.keywords
            ):
                self._forbid(node)
            if (
                func.attr == "setdefault"
                and node.args
                and _literal(node.args[0]) in OWNED_ATTRS
            ):
                self._forbid(node)
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, str) and node.value in RETIRED_ROW_FLAGS:
            self._record("retired_row_flag", node, node.value)

    def _visit_collection(self, node: ast.List | ast.Tuple | ast.Set) -> None:
        values = {_literal(element) for element in node.elts}
        values.discard(None)
        if VOCABULARY_ANCHOR in values and values & VOCABULARY_PARTNERS:
            self._record("vocabulary_copy", node, "|".join(sorted(values)))
        self.generic_visit(node)

    def visit_List(self, node: ast.List) -> None:
        self._visit_collection(node)

    def visit_Tuple(self, node: ast.Tuple) -> None:
        self._visit_collection(node)

    def visit_Set(self, node: ast.Set) -> None:
        self._visit_collection(node)


def collect(
    source_root: Path, *, repo_root: Path | None = None
) -> tuple[list[Finding], list[ForbiddenWrite]]:
    repo = (repo_root or _repo_root()).resolve()
    source = source_root if source_root.is_absolute() else repo / source_root
    findings: list[Finding] = []
    forbidden: list[ForbiddenWrite] = []
    for path in sorted(source.rglob("*.py")):
        relative_path = path.relative_to(repo).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=relative_path)
        visitor = _Visitor(relative_path=relative_path)
        visitor.visit(tree)
        findings.extend(visitor.findings)
        forbidden.extend(visitor.forbidden)
    return findings, forbidden


def _counters(findings: list[Finding]) -> dict[str, Counter[str]]:
    counters: dict[str, Counter[str]] = {category: Counter() for category in CATEGORIES}
    for finding in findings:
        counters[finding.category][finding.key] += 1
    return counters


def _read_baseline(path: Path) -> dict[str, Counter[str]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(payload, dict)
        or payload.get("schema_version") != BASELINE_SCHEMA_VERSION
    ):
        raise ValueError(f"Unsupported keypoint review vocabulary baseline: {path}")
    result: dict[str, Counter[str]] = {}
    for category in CATEGORIES:
        section = payload.get(category)
        if not isinstance(section, dict) or not isinstance(section.get("entries"), dict):
            raise ValueError(f"Baseline section {category!r} is malformed: {path}")
        counts: Counter[str] = Counter()
        for key, count in section["entries"].items():
            if not isinstance(key, str) or not isinstance(count, int) or count < 1:
                raise ValueError(f"Invalid baseline entry in {category}: {key!r}")
            counts[key] = count
        if section.get("count") != sum(counts.values()):
            raise ValueError(f"Baseline count for {category} is inconsistent: {path}")
        result[category] = counts
    return result


def _write_baseline(path: Path, findings: list[Finding]) -> None:
    counters = _counters(findings)
    payload: dict[str, object] = {
        "schema_version": BASELINE_SCHEMA_VERSION,
        "source_root": DEFAULT_SOURCE_ROOT.as_posix(),
    }
    for category in CATEGORIES:
        payload[category] = {
            "count": sum(counters[category].values()),
            "entries": dict(sorted(counters[category].items())),
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


_ADVICE = {
    "retired_row_flag": (
        "training_eligible is retired; gate rows on usable_keypoints"
    ),
    "vocabulary_copy": (
        "a new literal list of review states; for keypoint runs import "
        "KEYPOINT_REVIEW_STATES from fisheye.shared.keypoint_review_state. "
        "Detection, mask and crop review have no owner module yet: reuse an "
        "existing list or give that review type one owner"
    ),
}


def check(
    *,
    source_root: Path = DEFAULT_SOURCE_ROOT,
    baseline_path: Path = DEFAULT_BASELINE,
    repo_root: Path | None = None,
    update_on_shrink: bool = True,
) -> int:
    repo = (repo_root or _repo_root()).resolve()
    baseline = baseline_path if baseline_path.is_absolute() else repo / baseline_path
    findings, forbidden = collect(source_root, repo_root=repo)
    if forbidden:
        print(
            "Only fisheye.shared.keypoint_review_state may write "
            f"attrs[{STATUS_ATTR!r}] or attrs[{STATUS_LATEST_ATTR!r}]; use "
            "write_keypoint_review_status() or record_keypoint_review_status_latest():",
            file=sys.stderr,
        )
        for item in forbidden:
            print(f"  {item.relative_path}:{item.line} ({item.symbol})", file=sys.stderr)
        return 1

    current = _counters(findings)
    expected = _read_baseline(baseline)
    details = {finding.key: finding for finding in findings}
    failed = False
    shrunk = 0
    for category in CATEGORIES:
        added = current[category] - expected[category]
        shrunk += sum((expected[category] - current[category]).values())
        if added:
            failed = True
            print(
                f"Keypoint review vocabulary ratchet failed ({category}): "
                f"{_ADVICE[category]}:",
                file=sys.stderr,
            )
            for key, count in sorted(added.items()):
                item = details[key]
                print(
                    f"  {item.relative_path}:{item.line} ({item.symbol}) x{count}",
                    file=sys.stderr,
                )
    if failed:
        return 1
    if shrunk and update_on_shrink:
        _write_baseline(baseline, findings)
        print(f"Tightened keypoint review vocabulary baseline by {shrunk} entr(y/ies).")
    elif shrunk:
        print(f"Keypoint review vocabulary baseline can shrink by {shrunk} entr(y/ies).")
    print(
        "Keypoint review vocabulary ratchet passed: "
        + ", ".join(
            f"{sum(current[category].values())} grandfathered {category}"
            for category in CATEGORIES
        )
        + "."
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--write-baseline", action="store_true")
    parser.add_argument("--no-update-on-shrink", action="store_true")
    args = parser.parse_args(argv)
    if args.write_baseline:
        findings, forbidden = collect(args.source_root)
        if forbidden:
            for item in forbidden:
                print(f"{item.relative_path}:{item.line}: forbidden status write", file=sys.stderr)
            return 1
        baseline = args.baseline if args.baseline.is_absolute() else _repo_root() / args.baseline
        _write_baseline(baseline, findings)
        print(f"Wrote keypoint review vocabulary baseline: {baseline}")
        return 0
    return check(
        source_root=args.source_root,
        baseline_path=args.baseline,
        update_on_shrink=not args.no_update_on_shrink,
    )


if __name__ == "__main__":
    raise SystemExit(main())
