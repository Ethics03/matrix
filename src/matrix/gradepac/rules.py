"""Rule checks: built-in rules over the final state of the world.

Each rule runs a small shell command in the live sandbox as root and turns its
exit code into pass or fail. Exit code 0 passes and 1 fails; anything else
means the rule itself couldn't run, which is the scenario's problem.
"""

from __future__ import annotations

import shlex
from typing import TYPE_CHECKING

from matrix.errors import InfraError, ScenarioError
from matrix.gradepac.grade import CheckResult
from matrix.gradepac.grader import GRADER_DIR, GradingContext
from matrix.sandbox import ROOT_USER

if TYPE_CHECKING:
    from matrix.gradepac.config import RuleCheckConfig

RULE_TIMEOUT_SECONDS = 30.0


def rule_command(config: RuleCheckConfig) -> str:
    """The shell command that evaluates a rule. Exit 0 passes, 1 fails."""
    path = shlex.quote(config.path)
    missing = f"test -f {path} || exit 1"
    match config.rule:
        case "file_exists":
            return f"test -f {path}"
        case "file_contains":
            text = shlex.quote(config.text or "")
            return f"{missing}; grep -qF -- {text} {path}"
        case "file_matches":
            reference = shlex.quote(f"{GRADER_DIR}/{config.expected}")
            return f"{missing}; cmp -s {path} {reference}"


class RuleCheck:
    """One built-in rule, reported as one result."""

    def __init__(self, config: RuleCheckConfig) -> None:
        self.config = config
        self.command = rule_command(config)

    async def run(self, context: GradingContext) -> list[CheckResult]:
        result = await context.sandbox.exec(
            self.command, user=ROOT_USER, timeout=RULE_TIMEOUT_SECONDS
        )
        if result.timed_out:
            raise InfraError(
                "sandbox.exec_timeout",
                f"rule {self.config.name!r} took over {RULE_TIMEOUT_SECONDS:g}s",
            )
        if result.exit_code not in (0, 1):
            raise ScenarioError(
                "grader.rule_error",
                f"rule {self.config.name!r} couldn't run "
                f"(exit {result.exit_code}): {result.stderr.strip()[-500:]}",
            )
        return [
            CheckResult(
                name=self.config.name,
                kind=self.config.kind,
                passed=result.exit_code == 0,
                evidence=[f"state:{self.config.path}"],
                detail=f"{self.config.rule} {self.config.path}",
            )
        ]
