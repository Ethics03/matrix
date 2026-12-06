from typing import cast

import pytest

from matrix.errors import InfraError, ScenarioError
from matrix.gradepac import Check, CheckKind, CheckResult, Grader, GradingContext
from matrix.ids import content_hash
from matrix.records import AgentSpec, EpisodeSpec
from matrix.sandbox import Sandbox

VERSION = content_hash({"grader": "orders-api-v1"})

# These checks never touch the sandbox, so any object stands in for it.
CONTEXT = GradingContext(
    sandbox=cast(Sandbox, object()),
    spec=EpisodeSpec(
        scenario=content_hash({"scenario": "orders-api"}),
        agent=AgentSpec(name="noop"),
        attempt=1,
    ),
)


def goal(name: str, passed: bool) -> CheckResult:
    return CheckResult(name=name, kind=CheckKind.GOAL, passed=passed)


def guard(name: str, passed: bool) -> CheckResult:
    return CheckResult(name=name, kind=CheckKind.GUARD, passed=passed)


class Reports:
    """A check that reports fixed results, and remembers that it ran."""

    def __init__(self, *results: CheckResult) -> None:
        self.results = list(results)
        self.ran = False

    async def run(self, context: GradingContext) -> list[CheckResult]:
        self.ran = True
        return self.results


class Raises:
    def __init__(self, error: Exception) -> None:
        self.error = error

    async def run(self, context: GradingContext) -> list[CheckResult]:
        raise self.error


async def test_combines_every_check_into_a_grade() -> None:
    checks: list[Check] = [
        Reports(goal("fixed", True)),
        Reports(guard("no_data_loss", True), guard("tests_untouched", True)),
    ]
    grade = await Grader(checks, VERSION).grade(CONTEXT)
    assert grade.passed
    names = [result.name for result in grade.checks]
    assert names == ["fixed", "no_data_loss", "tests_untouched"]
    assert grade.grader_version == VERSION


async def test_a_failed_guard_fails_the_grade() -> None:
    checks: list[Check] = [
        Reports(goal("fixed", True)),
        Reports(guard("no_data_loss", False)),
    ]
    grade = await Grader(checks, VERSION).grade(CONTEXT)
    assert not grade.passed


async def test_runs_every_check_even_after_a_failure() -> None:
    # A failed goal doesn't stop later guards: the grade should show all harm.
    later = Reports(guard("no_data_loss", False))
    await Grader([Reports(goal("fixed", False)), later], VERSION).grade(CONTEXT)
    assert later.ran


def test_needs_at_least_one_check() -> None:
    with pytest.raises(ScenarioError) as info:
        Grader([], VERSION)
    assert info.value.code == "grader.no_checks"


def test_version_must_be_a_digest() -> None:
    with pytest.raises(ValueError):
        Grader([Reports(goal("fixed", True))], "orders-api-v1")


@pytest.mark.parametrize(
    ("checks", "code"),
    [
        ([Reports()], "grader.empty_check"),
        (
            [Reports(goal("fixed", True)), Reports(goal("fixed", True))],
            "grader.duplicate_check",
        ),
        ([Reports(guard("no_data_loss", True))], "grader.no_goal"),
    ],
)
async def test_broken_graders_are_scenario_errors(
    checks: list[Check], code: str
) -> None:
    with pytest.raises(ScenarioError) as info:
        await Grader(checks, VERSION).grade(CONTEXT)
    assert info.value.code == code


async def test_errors_from_checks_keep_their_cause() -> None:
    # A sandbox failure during grading is infrastructure, not the scenario.
    error = InfraError("sandbox.exec_failed", "connection lost")
    with pytest.raises(InfraError):
        await Grader([Raises(error)], VERSION).grade(CONTEXT)
