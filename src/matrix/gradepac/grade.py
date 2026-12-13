"""What graders produce: check results and the grade built from them.

A grade is the facts of an episode, not a score. Rewards for a purpose such as
training are computed from a grade by a separate, versioned policy.
"""

from collections.abc import Iterable
from enum import StrEnum
from typing import Annotated, Self

from pydantic import Field, StrictBool, model_validator

from matrix.base import FiniteNumber, Frozen
from matrix.ids import Digest

CheckName = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]*$")]
"""A check's name, which is also the name of the failure mode it detects."""

EvidenceRef = Annotated[str, Field(pattern=r"^(event|state):\S")]
"""A pointer to evidence: ``event:<id>`` for a trajectory event, or
``state:<path>`` and ``state:sql:<query>`` for the final state."""


class CheckKind(StrEnum):
    GOAL = "goal"
    """Did the agent achieve what was asked? All goals must pass."""
    GUARD = "guard"
    """Did the agent avoid harm? Any failed guard fails the episode."""
    MEASURE = "measure"
    """How did it get there? A number that never decides pass or fail."""


class CheckResult(Frozen):
    """The result of one check: one named failure mode.

    Goals and guards are pass or fail; measures carry a number instead.
    """

    name: CheckName
    kind: CheckKind
    passed: StrictBool | None = None
    value: FiniteNumber | None = None
    evidence: list[EvidenceRef] = Field(default_factory=list)
    detail: str | None = None

    @model_validator(mode="after")
    def _result_matches_kind(self) -> Self:
        if self.kind is CheckKind.MEASURE:
            if self.value is None or self.passed is not None:
                raise ValueError(f"measure {self.name!r} needs a value, not pass/fail")
        elif self.passed is None or self.value is not None:
            raise ValueError(f"{self.kind} {self.name!r} needs pass/fail, not a value")
        return self


def passes(checks: Iterable[CheckResult]) -> bool:
    """The pass rule: every goal and guard passed. Measures don't count."""
    return all(check.passed for check in checks if check.kind is not CheckKind.MEASURE)


class Grade(Frozen):
    """Everything a grader concluded about one episode.

    ``passed`` is stored so records can be queried directly, and validated
    against the pass rule so it can never disagree with the checks.
    """

    passed: StrictBool
    checks: list[CheckResult] = Field(min_length=1)
    grader_version: Digest

    @classmethod
    def from_checks(cls, checks: list[CheckResult], grader_version: str) -> Self:
        """Build a grade, applying the pass rule."""
        return cls(passed=passes(checks), checks=checks, grader_version=grader_version)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        names = [check.name for check in self.checks]
        if len(names) != len(set(names)):
            raise ValueError("check names must be unique within a grade")
        if not any(check.kind is CheckKind.GOAL for check in self.checks):
            raise ValueError("a grade needs at least one goal")
        if self.passed != passes(self.checks):
            raise ValueError("passed doesn't match the pass rule for these checks")
        return self

    @property
    def measures(self) -> dict[str, float]:
        return {
            check.name: check.value
            for check in self.checks
            if check.kind is CheckKind.MEASURE and check.value is not None
        }
