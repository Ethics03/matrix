"""Checks, and the grader that runs them.

A check detects one or more named failure modes and returns a result for
each. A grader runs its scenario's checks against the live world after the
agent has stopped, and combines their results into a grade.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from matrix.errors import ScenarioError
from matrix.gradepac.grade import CheckKind, CheckResult, Grade
from matrix.ids import validate_digest

if TYPE_CHECKING:
    from matrix.records import EpisodeSpec
    from matrix.sandbox import Sandbox

GRADER_DIR = "/grader"
"""Where the scenario's grader folder is copied in the sandbox, after the
agent's processes have stopped."""


@dataclass(frozen=True)
class GradingContext:
    """What checks can look at.

    ``sandbox`` is the live world, after every process the agent started has
    stopped. Checks run their commands in it as ``ROOT_USER``.
    """

    sandbox: Sandbox
    spec: EpisodeSpec


class Check(Protocol):
    """Detects named failure modes and reports a result for each."""

    async def run(self, context: GradingContext) -> list[CheckResult]:
        """Return one result per named failure mode this check covers.

        A check that can't produce a verdict, for example because its script
        crashed or wrote malformed results, raises ``ScenarioError``: a broken
        check is the scenario's fault, never the agent's.
        """
        ...


class Grader:
    """A scenario's checks, and the version that identifies them."""

    def __init__(self, checks: Sequence[Check], version: str) -> None:
        if not checks:
            raise ScenarioError("grader.no_checks", "a grader needs at least one check")
        self.checks = tuple(checks)
        self.version = validate_digest(version)

    async def grade(self, context: GradingContext) -> Grade:
        """Run every check, in order, and build the grade.

        Checks run one after another because a check may change the world,
        for example by running the scenario's tests. Errors from a check
        propagate unchanged, so a sandbox failure stays an infrastructure
        error rather than being blamed on the scenario.
        """
        results: list[CheckResult] = []
        for check in self.checks:
            reported = await check.run(context)
            if not reported:
                raise ScenarioError(
                    "grader.empty_check", f"{type(check).__name__} reported no results"
                )
            results.extend(reported)

        duplicates = sorted(
            name for name, n in Counter(r.name for r in results).items() if n > 1
        )
        if duplicates:
            raise ScenarioError(
                "grader.duplicate_check",
                f"more than one result named {', '.join(duplicates)}",
            )
        if not any(result.kind is CheckKind.GOAL for result in results):
            raise ScenarioError("grader.no_goal", "no check reported a goal")
        return Grade.from_checks(results, self.version)
