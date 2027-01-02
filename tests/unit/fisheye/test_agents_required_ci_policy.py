from __future__ import annotations

from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
AGENT_INSTRUCTIONS_PATH = REPOSITORY_ROOT / "AGENTS.md"
POLICY_HEADING = "## Required CI and Integration Rule"
POLICY_MARKER = "<!-- required-ci-integration-contract:v3 -->"


def _required_ci_policy() -> str:
    text = AGENT_INSTRUCTIONS_PATH.read_text(encoding="utf-8")
    assert text.count(POLICY_HEADING) == 1
    section = text.split(POLICY_HEADING, maxsplit=1)[1]
    section = section.split("\n## ", maxsplit=1)[0]
    return " ".join(section.split())


def test_required_ci_policy_blocks_merge_integration_and_promotion() -> None:
    policy = _required_ci_policy()

    assert POLICY_MARKER in policy
    assert "must not be merged" in policy
    assert "integrated into another merge candidate" in policy
    assert "fast-forwarded into the shared `/groups` checkout" in policy
    assert "used to activate a production selector/publication" in policy
    assert "every required CI check" in policy
    assert "completed successfully" in policy


def test_required_ci_policy_separates_the_fast_run_from_merge_evidence() -> None:
    policy = _required_ci_policy()

    assert "A pull request's own run is the fast run" in policy
    assert "evidence only that the change is ready for review" in policy
    assert "Merge evidence is the full run" in policy
    assert "on the exact merge candidate that contains the change" in policy
    assert "intentionally inapplicable to that run by this contract" in policy
    assert "they are unrun evidence for merging" in policy
    assert "`ci-required` fails in a fast run" in policy
    assert "Nothing is merged or integrated into `main`" in policy
    assert "without the full green run on the combined commit" in policy
    assert (
        "For admission into a merge-queue batch branch, the required CI check "
        "for a change is a green `ci-fast` on the pull request's head"
    ) in policy
    assert (
        "A pull request that ran in full mode, automatically or with the "
        "`ci-full` label, is admitted on a green `ci-required` instead, "
        "because its `ci-fast` is skipped"
    ) in policy
    assert "Building a batch is not itself merging or integrating into `main`" in policy
    assert "The batch branch is the merge candidate" in policy
    assert "its full green run is the merge evidence for every member" in policy
    assert "Wherever this file says to wait for green required CI" in policy
    assert "it means the full run" in policy
    assert "A green `ci-fast` does not satisfy it" in policy
    assert "the failing member is removed and the batch is rebuilt" in policy
    assert "add the `ci-full` label" in policy


def test_required_ci_policy_distinguishes_incomplete_handoff() -> None:
    policy = _required_ci_policy()

    assert "explicitly incomplete work" in policy
    assert "every failing or unrun check" in policy
    assert "not authorization to merge, integrate, promote" in policy
    assert "reported as not merge-ready" in policy


def test_required_ci_policy_defines_fail_closed_same_tree_integration() -> None:
    policy = _required_ci_policy()

    assert "successful full CI run on the exact integrated commit" in policy
    assert "successful `main-integration` same-tree gate" in policy
    assert "first parent is an ancestor" in policy
    assert "landed tree is identical" in policy
    assert "attested tested PR tree" in policy
    assert "active strict required-check ruleset has no bypass actors" in policy
    assert "requires a successful manual full CI run" in policy


def test_required_ci_policy_tiers_preview_deployments_by_data_risk() -> None:
    policy = _required_ci_policy()

    assert "the user's live labeling server" in policy
    assert "Tier 1, presentation-only" in policy
    assert "only static assets or user-visible strings" in policy
    assert "does not change which requests the browser sends, their payloads" in policy
    assert "when a write-capable control is enabled" in policy
    assert "self-checking cutover" in policy
    assert "Tier 2, everything else" in policy
    assert "any server-side code change other than a string literal" in policy
    assert "A server rollback does not undo written data" in policy
    assert "When unsure which tier applies, use Tier 2" in policy
    assert "must state the tier and a one-line reason" in policy
