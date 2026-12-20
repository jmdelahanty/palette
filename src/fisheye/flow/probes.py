"""Named validators and gates for ``fisheye.flow.chain``.

A chain definition names a validator for every step and may name a gate. The
names resolve here and nowhere else, so a definition or a campaign config can
never point the runner at arbitrary code.

A probe is a thin call into a validator Palette already has. It is given the
task values the definition lists for it, opens the evidence itself, and

- returns the evidence digest (64 lowercase hex characters) when the claim
  holds, or
- raises ``ProbeNotSatisfied`` saying why it does not.

Nothing here is written for the runner's convenience: a probe must not decide
anything its underlying validator does not already decide. Adding an entry is
a code change with a test.
"""

from __future__ import annotations

from typing import Callable, Mapping

Probe = Callable[[Mapping[str, str]], str]


class ProbeNotSatisfied(ValueError):
    """The evidence does not (yet) support the claim; the reason is the message."""


# Step validators: "this step's destination is published and valid".
VALIDATORS: dict[str, Probe] = {}

# Gates: "this recording may proceed", decided from validated evidence in the
# store (for example an accepted review). A gate never waits and is never
# written by the runner.
GATES: dict[str, Probe] = {}


__all__ = ["GATES", "Probe", "ProbeNotSatisfied", "VALIDATORS"]
