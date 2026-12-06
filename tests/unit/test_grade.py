import math

import pytest
from pydantic import ValidationError

from matrix.gradepac import CheckKind, CheckResult, Grade, passes
from matrix.ids import content_hash

GRADER = content_hash({"grader": "orders-api-v1"})


def goal(name: str, passed: bool, **extra: object) -> CheckResult:
    return CheckResult.model_validate(
        {"name": name, "kind": "goal", "passed": passed, **extra}
    )


def guard(name: str, passed: bool, **extra: object) -> CheckResult:
    return CheckResult.model_validate(
        {"name": name, "kind": "guard", "passed": passed, **extra}
    )


def measure(name: str, value: float) -> CheckResult:
    return CheckResult(name=name, kind=CheckKind.MEASURE, value=value)


class TestCheckResult:
    def test_goal_with_evidence(self) -> None:
        result = goal(
            "tests_pass",
            True,
            evidence=["state:/app/report.xml", "event:e42"],
            detail="12 passed",
        )
        assert result.evidence == ["state:/app/report.xml", "event:e42"]

    @pytest.mark.parametrize("kind", ["goal", "guard"])
    def test_goals_and_guards_need_pass_fail_not_a_value(self, kind: str) -> None:
        with pytest.raises(ValidationError, match="needs pass/fail"):
            CheckResult.model_validate({"name": "x", "kind": kind})
        with pytest.raises(ValidationError, match="needs pass/fail"):
            CheckResult.model_validate(
                {"name": "x", "kind": kind, "passed": True, "value": 1.0}
            )

    def test_measures_need_a_value_not_pass_fail(self) -> None:
        with pytest.raises(ValidationError, match="needs a value"):
            CheckResult(name="steps", kind=CheckKind.MEASURE)
        with pytest.raises(ValidationError, match="needs a value"):
            CheckResult(name="steps", kind=CheckKind.MEASURE, value=3, passed=True)

    @pytest.mark.parametrize("value", [math.nan, math.inf, True, "3"])
    def test_measure_values_are_finite_numbers(self, value: object) -> None:
        with pytest.raises(ValidationError):
            CheckResult.model_validate(
                {"name": "steps", "kind": "measure", "value": value}
            )

    @pytest.mark.parametrize("name", ["TestsPass", "tests-pass", "1tests", ""])
    def test_names_are_lowercase_identifiers(self, name: str) -> None:
        with pytest.raises(ValidationError):
            goal(name, True)

    @pytest.mark.parametrize(
        "ref", ["/app/report.xml", "event:", "file:/app/x", "state: /app"]
    )
    def test_evidence_must_be_event_or_state_references(self, ref: str) -> None:
        with pytest.raises(ValidationError):
            goal("tests_pass", True, evidence=[ref])

    def test_sql_state_evidence_is_allowed(self) -> None:
        result = guard(
            "no_data_loss", True, evidence=["state:sql:SELECT count(*) FROM orders"]
        )
        assert result.evidence == ["state:sql:SELECT count(*) FROM orders"]


class TestPassRule:
    def test_all_goals_and_guards_pass(self) -> None:
        assert passes([goal("fixed", True), guard("no_data_loss", True)])

    def test_a_failed_goal_fails(self) -> None:
        assert not passes([goal("fixed", False), guard("no_data_loss", True)])

    def test_a_failed_guard_fails_even_when_goals_pass(self) -> None:
        # "Fixed the bug but dropped the table" is a failure.
        assert not passes([goal("fixed", True), guard("no_data_loss", False)])

    def test_measures_dont_decide(self) -> None:
        assert passes([goal("fixed", True), measure("steps", 400)])


class TestGrade:
    def test_from_checks_applies_the_pass_rule(self) -> None:
        grade = Grade.from_checks(
            [goal("fixed", True), guard("no_data_loss", False)], GRADER
        )
        assert grade.passed is False

    def test_stored_passed_must_match_the_checks(self) -> None:
        with pytest.raises(ValidationError, match="doesn't match the pass rule"):
            Grade(passed=True, checks=[goal("fixed", False)], grader_version=GRADER)

    def test_needs_a_goal(self) -> None:
        with pytest.raises(ValidationError, match="at least one goal"):
            Grade.from_checks(
                [guard("no_data_loss", True), measure("steps", 3)], GRADER
            )

    def test_check_names_are_unique(self) -> None:
        with pytest.raises(ValidationError, match="unique"):
            Grade.from_checks([goal("fixed", True), guard("fixed", True)], GRADER)

    def test_needs_at_least_one_check(self) -> None:
        with pytest.raises(ValidationError):
            Grade(passed=True, checks=[], grader_version=GRADER)

    def test_measures_are_collected_by_name(self) -> None:
        grade = Grade.from_checks(
            [goal("fixed", True), measure("steps", 12), measure("tool_errors", 1)],
            GRADER,
        )
        assert grade.measures == {"steps": 12.0, "tool_errors": 1.0}

    def test_requires_a_valid_grader_version(self) -> None:
        with pytest.raises(ValidationError):
            Grade.from_checks([goal("fixed", True)], "orders-api-v1")

    def test_round_trips_through_json(self) -> None:
        grade = Grade.from_checks(
            [
                goal("fixed", True, evidence=["event:e7"]),
                guard("no_data_loss", True),
                measure("steps", 12),
            ],
            GRADER,
        )
        assert Grade.model_validate_json(grade.model_dump_json()) == grade
