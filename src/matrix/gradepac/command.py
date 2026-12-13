"""Command checks: a scenario's own script, run in the live world.

A command check is also how custom checks are written: the script can be in
any language, runs inside the sandbox rather than inside Matrix, and reports
named results by writing a results file. Without one, its exit code decides a
single result named after the check.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from pydantic import Field, StrictBool, ValidationError

from matrix.base import FiniteNumber, Frozen
from matrix.errors import ScenarioError
from matrix.gradepac.grade import CheckKind, CheckName, CheckResult, EvidenceRef
from matrix.gradepac.grader import GRADER_DIR, GradingContext
from matrix.sandbox import ROOT_USER

if TYPE_CHECKING:
    from matrix.gradepac.config import CommandCheckConfig

RESULTS_PATH = f"{GRADER_DIR}/out/results.json"
"""Where a command check's script writes its named results. Also passed to the
script as ``MATRIX_RESULTS``."""

_NO_RESULTS_FILE = 3
_READ_RESULTS = (
    f"if [ -f {RESULTS_PATH} ]; then cat {RESULTS_PATH}; "
    f"else exit {_NO_RESULTS_FILE}; fi"
)
_SETUP_TIMEOUT_SECONDS = 30.0


class _Entry(Frozen):
    """One entry in a results file. ``kind`` defaults to the check's kind."""

    name: CheckName
    kind: CheckKind | None = None
    passed: StrictBool | None = None
    value: FiniteNumber | None = None
    evidence: list[EvidenceRef] = Field(default_factory=list)
    detail: str | None = None


class _ResultsFile(Frozen):
    checks: list[_Entry]


class CommandCheck:
    """Runs a scenario's script as root, from the grader folder."""

    def __init__(self, config: CommandCheckConfig) -> None:
        self.config = config

    async def run(self, context: GradingContext) -> list[CheckResult]:
        sandbox = context.sandbox
        # A results file left by an earlier check must never be read as ours.
        await sandbox.exec(
            f"rm -f {RESULTS_PATH} && mkdir -p {GRADER_DIR}/out",
            user=ROOT_USER,
            timeout=_SETUP_TIMEOUT_SECONDS,
        )
        script = await sandbox.exec(
            self.config.run,
            user=ROOT_USER,
            timeout=self.config.timeout,
            cwd=GRADER_DIR,
            env={"MATRIX_RESULTS": RESULTS_PATH},
        )
        if script.timed_out:
            raise ScenarioError(
                "grader.timeout",
                f"check {self.config.name!r} took over {self.config.timeout:g}s",
            )

        written = await sandbox.exec(
            _READ_RESULTS, user=ROOT_USER, timeout=_SETUP_TIMEOUT_SECONDS
        )
        if written.exit_code == _NO_RESULTS_FILE:
            return [self._from_exit_code(script.exit_code, script.stderr)]
        if not written.ok or written.truncated:
            raise ScenarioError(
                "grader.bad_result", f"couldn't read {RESULTS_PATH} in full"
            )
        return self._from_results_file(written.stdout)

    def _from_exit_code(self, exit_code: int, stderr: str) -> CheckResult:
        detail = f"exit code {exit_code}"
        if exit_code != 0 and stderr.strip():
            detail += f": {stderr.strip()[-500:]}"
        return CheckResult(
            name=self.config.name,
            kind=self.config.kind,
            passed=exit_code == 0,
            detail=detail,
        )

    def _from_results_file(self, text: str) -> list[CheckResult]:
        try:
            entries = _ResultsFile.model_validate(json.loads(text)).checks
            return [
                CheckResult(
                    name=entry.name,
                    kind=entry.kind or self.config.kind,
                    passed=entry.passed,
                    value=entry.value,
                    evidence=entry.evidence,
                    detail=entry.detail,
                )
                for entry in entries
            ]
        except (json.JSONDecodeError, ValidationError) as error:
            raise ScenarioError(
                "grader.bad_result",
                f"check {self.config.name!r} wrote invalid results: {error}",
            ) from error
