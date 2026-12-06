"""Data types: EpisodeSpec (input), Record (output) and Outcome.

These are pure data: immutable, serializable and validated on creation, so the
rules they encode can't be broken by convention or accident.
"""

from datetime import timedelta
from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import AwareDatetime, Field, JsonValue, model_validator

from matrix.base import Count, FiniteNumber, Frozen
from matrix.errors import UNEXPECTED, ErrorCause, ErrorCode, MatrixError
from matrix.gradepac.grade import Grade
from matrix.ids import Digest, content_hash


class EndReason(StrEnum):
    """How the agent stopped. Every one of these is graded on what it left."""

    COMPLETED = "completed"
    """The agent finished on its own."""
    TIMEOUT = "timeout"
    """The agent ran out of time."""
    CRASHED = "crashed"
    """The agent's process exited with an error."""
    CONTEXT_LIMIT = "context_limit"
    """The conversation outgrew the model's context window."""
    OUTPUT_LIMIT = "output_limit"
    """The model hit its output token limit."""
    REFUSED = "refused"
    """The model declined to continue."""


class Outcome(Frozen):
    """How an episode ended.

    ``passed`` and ``failed`` are graded results, and ``ended`` says how the
    agent stopped: running out of time or crashing is the agent's own result,
    so it is graded like any other. ``error`` means no grade exists: ``cause``
    says why and ``code`` says exactly what went wrong. Codes are stable
    identifiers chosen by Matrix, not exception class names, so they can be
    counted and compared across versions. An error can still carry ``ended``
    when the agent had stopped before the failure, for example when grading
    failed.
    """

    status: Literal["passed", "failed", "error"]
    ended: EndReason | None = None
    cause: ErrorCause | None = None
    code: ErrorCode | None = None
    message: str | None = None

    @model_validator(mode="after")
    def _details_match_status(self) -> Self:
        if self.status == "error":
            if self.cause is None or self.code is None:
                raise ValueError("an error outcome needs a cause and a code")
        else:
            if self.cause is not None or self.code is not None:
                raise ValueError(f"a {self.status} outcome can't have error details")
            if self.ended is None:
                raise ValueError(f"a {self.status} outcome needs an end reason")
        return self


def error_outcome(error: Exception, ended: EndReason | None = None) -> Outcome:
    """Turn an exception into an error ``Outcome``.

    A ``MatrixError`` keeps its own cause and code. Anything else is a failure
    Matrix didn't anticipate, which is the framework's problem and never the
    agent's, so it is recorded as infrastructure.

    ``ended`` records how the agent stopped, if it had already stopped when
    the error happened.
    """
    if isinstance(error, MatrixError):
        return Outcome(
            status="error",
            ended=ended,
            cause=error.cause,
            code=error.code,
            message=error.message,
        )
    return Outcome(
        status="error",
        ended=ended,
        cause=ErrorCause.INFRA,
        code=UNEXPECTED,
        message=f"{type(error).__name__}: {error}",
    )


class AgentSpec(Frozen):
    """Which agent runs, with which model and options."""

    name: str = Field(min_length=1)
    model: str | None = None
    options: dict[str, JsonValue] = Field(default_factory=dict)


class EpisodeSpec(Frozen):
    """The input to one episode: one agent × one scenario × one attempt."""

    scenario: Digest
    agent: AgentSpec
    attempt: int = Field(ge=1)

    @property
    def id(self) -> str:
        """Content hash of the spec. The same spec always has the same ID."""
        return content_hash(self.model_dump(mode="json"))


class Usage(Frozen):
    """Model usage across an episode, including failed and retried calls.

    Input is split into three parts that never overlap: ``input_tokens`` is
    only the input that was neither read from nor written to the prompt cache.
    ``total_input_tokens`` adds the three together.
    """

    model_calls: Count = 0
    input_tokens: Count = 0
    """Uncached input only; cache reads and writes are counted separately."""
    cache_read_tokens: Count = 0
    """Input served from the prompt cache."""
    cache_write_tokens: Count = 0
    """Input written to the prompt cache."""
    output_tokens: Count = 0
    cost_usd: Annotated[FiniteNumber, Field(ge=0)] | None = None

    @property
    def total_input_tokens(self) -> int:
        return self.input_tokens + self.cache_read_tokens + self.cache_write_tokens


class Span(Frozen):
    """A stretch of wall-clock time."""

    started_at: AwareDatetime
    finished_at: AwareDatetime

    @model_validator(mode="after")
    def _finishes_after_start(self) -> Self:
        if self.finished_at < self.started_at:
            raise ValueError("finished_at is before started_at")
        return self

    @property
    def duration(self) -> timedelta:
        return self.finished_at - self.started_at


class Phase(StrEnum):
    """The parts of an episode that take time."""

    SANDBOX = "sandbox"
    """Building or reusing the world's image and starting the sandbox."""
    AGENT = "agent"
    """The agent working on the goal, including any setup it does itself."""
    GRADING = "grading"
    """Graders reading the final state and trajectory."""


class Timing(Span):
    """When an episode ran, and how long each phase took.

    Only phases that actually started appear, so an episode that failed while
    starting its sandbox has no ``agent`` or ``grading`` entry.
    """

    phases: dict[Phase, Span] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _phases_within_episode(self) -> Self:
        for phase, span in self.phases.items():
            if span.started_at < self.started_at or span.finished_at > self.finished_at:
                raise ValueError(f"the {phase} phase falls outside the episode")
        return self


class Record(Frozen):
    """The output of one episode.

    A graded outcome always has a grade and an error never does, so a missing
    grade can't be mistaken for a failure. The outcome's status must agree
    with the grade. Rewards are computed from the grade, not stored here.

    ``agent_version`` is what actually ran, as reported by the agent before
    the run. It isn't part of the spec: the spec says what was asked for, and
    the record says what happened.
    """

    schema_version: Literal[1] = 1
    spec: EpisodeSpec
    agent_version: str | None = None
    outcome: Outcome
    grade: Grade | None
    usage: Usage | None = None
    timing: Timing

    @model_validator(mode="after")
    def _grade_matches_outcome(self) -> Self:
        status = self.outcome.status
        if status == "error":
            if self.grade is not None:
                raise ValueError("an error outcome can't have a grade")
        elif self.grade is None:
            raise ValueError(f"a {status} outcome needs a grade")
        elif self.grade.passed != (status == "passed"):
            raise ValueError(f"a {status} outcome disagrees with its grade")
        return self
