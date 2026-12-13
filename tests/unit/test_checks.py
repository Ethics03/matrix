"""Command and rule checks, against a scripted sandbox."""

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from matrix.errors import InfraError, ScenarioError
from matrix.gradepac import CheckKind, GradingContext
from matrix.gradepac.command import RESULTS_PATH, CommandCheck
from matrix.gradepac.config import CommandCheckConfig, RuleCheckConfig
from matrix.gradepac.rules import RuleCheck
from matrix.ids import content_hash
from matrix.records import AgentSpec, EpisodeSpec
from matrix.sandbox import ROOT_USER, ExecResult

SPEC = EpisodeSpec(
    scenario=content_hash({"scenario": "orders-api"}),
    agent=AgentSpec(name="noop"),
    attempt=1,
)


def done(exit_code: int = 0, stdout: str = "", **extra: object) -> ExecResult:
    return ExecResult.model_validate(
        {
            "exit_code": exit_code,
            "stdout": stdout,
            "stderr": "",
            "duration_seconds": 0.1,
            **extra,
        }
    )


class ScriptedSandbox:
    """Answers each command with ``respond(cmd)`` and records every call."""

    def __init__(self, respond: Callable[[str], ExecResult]) -> None:
        self.respond = respond
        self.calls: list[dict[str, object]] = []

    async def start(self) -> None:
        pass

    async def exec(
        self,
        cmd: str,
        *,
        user: str,
        timeout: float,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        stdin: bytes | None = None,
    ) -> ExecResult:
        self.calls.append({"cmd": cmd, "user": user, "cwd": cwd, "env": env})
        return self.respond(cmd)

    async def put(self, local: Path, remote: str) -> None:
        pass

    async def get(self, remote: str, local: Path) -> None:
        pass

    async def stop(self) -> None:
        pass


def context(sandbox: ScriptedSandbox) -> GradingContext:
    return GradingContext(sandbox=sandbox, spec=SPEC)


def command_check(**overrides: object) -> CommandCheck:
    fields = {
        "type": "command",
        "name": "tests_pass",
        "kind": "goal",
        "run": "pytest -q tests",
    }
    return CommandCheck(CommandCheckConfig.model_validate({**fields, **overrides}))


def command_sandbox(script: ExecResult, results: str | None) -> ScriptedSandbox:
    """The setup succeeds, the script returns ``script``, and the results file
    holds ``results`` (or doesn't exist)."""

    def respond(cmd: str) -> ExecResult:
        if cmd.startswith("rm -f"):
            return done()
        if cmd.startswith("if [ -f"):
            return done(3) if results is None else done(stdout=results)
        return script

    return ScriptedSandbox(respond)


class TestCommandCheck:
    async def test_exit_code_decides_without_a_results_file(self) -> None:
        sandbox = command_sandbox(done(0), results=None)
        [result] = await command_check().run(context(sandbox))
        assert (result.name, result.kind, result.passed) == (
            "tests_pass",
            CheckKind.GOAL,
            True,
        )

    async def test_non_zero_exit_fails_with_the_error_output(self) -> None:
        script = done(1, stderr="2 tests failed")
        [result] = await command_check().run(context(command_sandbox(script, None)))
        assert result.passed is False
        assert result.detail == "exit code 1: 2 tests failed"

    async def test_runs_as_root_from_the_grader_folder(self) -> None:
        sandbox = command_sandbox(done(0), results=None)
        await command_check().run(context(sandbox))
        setup, script, _ = sandbox.calls
        assert str(setup["cmd"]).startswith(f"rm -f {RESULTS_PATH}")
        assert script["cmd"] == "pytest -q tests"
        assert script["user"] == ROOT_USER
        assert script["cwd"] == "/grader"
        assert script["env"] == {"MATRIX_RESULTS": RESULTS_PATH}

    async def test_results_file_reports_named_results(self) -> None:
        results = json.dumps(
            {
                "checks": [
                    {
                        "name": "endpoint_fixed",
                        "passed": True,
                        "evidence": ["event:e7"],
                    },
                    {"name": "no_data_loss", "kind": "guard", "passed": False},
                    {"name": "slow_queries", "kind": "measure", "value": 3},
                ]
            }
        )
        found = await command_check().run(context(command_sandbox(done(1), results)))
        assert [(r.name, r.kind, r.passed, r.value) for r in found] == [
            ("endpoint_fixed", CheckKind.GOAL, True, None),
            ("no_data_loss", CheckKind.GUARD, False, None),
            ("slow_queries", CheckKind.MEASURE, None, 3.0),
        ]

    @pytest.mark.parametrize(
        "results",
        [
            "not json",
            '{"checks": [{"name": "fixed"}]}',
            '{"checks": [{"name": "Fixed", "passed": true}]}',
            '{"checks": [{"name": "fixed", "passed": true, "extra": 1}]}',
            '{"results": []}',
            '{"checks": [{"name": "fixed", "passed": "yes"}]}',  # not a boolean
        ],
    )
    async def test_invalid_results_are_scenario_errors(self, results: str) -> None:
        with pytest.raises(ScenarioError) as info:
            await command_check().run(context(command_sandbox(done(0), results)))
        assert info.value.code == "grader.bad_result"

    async def test_truncated_results_are_scenario_errors(self) -> None:
        def respond(cmd: str) -> ExecResult:
            if cmd.startswith("if [ -f"):
                return done(stdout='{"checks": [', truncated=True)
            return done()

        with pytest.raises(ScenarioError) as info:
            await command_check().run(context(ScriptedSandbox(respond)))
        assert info.value.code == "grader.bad_result"

    async def test_timeout_is_a_scenario_error(self) -> None:
        sandbox = command_sandbox(done(137, timed_out=True), results=None)
        with pytest.raises(ScenarioError) as info:
            await command_check(timeout=5).run(context(sandbox))
        assert info.value.code == "grader.timeout"


def rule_check(rule: str, **params: str) -> RuleCheck:
    fields = {
        "type": "rule",
        "name": "checked",
        "kind": "guard",
        "rule": rule,
        "path": "/app/hello.txt",
    }
    return RuleCheck(RuleCheckConfig.model_validate({**fields, **params}))


class TestRuleCheck:
    @pytest.mark.parametrize(("exit_code", "passed"), [(0, True), (1, False)])
    async def test_exit_code_decides(self, exit_code: int, passed: bool) -> None:
        sandbox = ScriptedSandbox(lambda cmd: done(exit_code))
        [result] = await rule_check("file_exists").run(context(sandbox))
        assert result.passed is passed
        assert result.kind is CheckKind.GUARD
        assert result.evidence == ["state:/app/hello.txt"]

    async def test_runs_as_root(self) -> None:
        sandbox = ScriptedSandbox(lambda cmd: done(0))
        await rule_check("file_exists").run(context(sandbox))
        assert sandbox.calls[0]["user"] == ROOT_USER

    def test_text_is_shell_quoted(self) -> None:
        check = rule_check("file_contains", text="it's done; rm -rf /")
        assert "grep -qF -- 'it'\"'\"'s done; rm -rf /'" in check.command

    def test_file_matches_compares_with_the_grader_copy(self) -> None:
        check = rule_check("file_matches", expected="tests/test_api.py")
        assert check.command.endswith("cmp -s /app/hello.txt /grader/tests/test_api.py")

    async def test_unexpected_exit_code_is_a_scenario_error(self) -> None:
        sandbox = ScriptedSandbox(lambda cmd: done(2))
        with pytest.raises(ScenarioError) as info:
            await rule_check("file_exists").run(context(sandbox))
        assert info.value.code == "grader.rule_error"

    async def test_timeout_is_infrastructure(self) -> None:
        # A rule is a trivial command; if it times out, the sandbox is at fault.
        sandbox = ScriptedSandbox(lambda cmd: done(124, timed_out=True))
        with pytest.raises(InfraError):
            await rule_check("file_exists").run(context(sandbox))
