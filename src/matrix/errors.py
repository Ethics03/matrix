"""Errors that know whose fault they are.

Every failure Matrix expects is a ``MatrixError`` carrying an ``ErrorCause``
and a stable code, so the runner can turn it straight into an error
``Outcome``. Raise the subclass for the cause: ``InfraError``, ``ConfigError``
or ``ScenarioError``.
"""

from typing import ClassVar

from pydantic import TypeAdapter

from matrix.records import EndReason, ErrorCause, ErrorCode, Outcome

_CODE = TypeAdapter(ErrorCode)

UNEXPECTED = "framework.unexpected"
"""The code for an exception Matrix didn't anticipate."""


class MatrixError(Exception):
    """A failure with a known cause and a stable, dotted code."""

    cause: ClassVar[ErrorCause]

    def __init__(self, code: str, message: str) -> None:
        if not isinstance(getattr(type(self), "cause", None), ErrorCause):
            raise TypeError(
                f"{type(self).__name__} has no cause; raise InfraError, "
                "ConfigError or ScenarioError instead"
            )
        # Both values go to Exception so the error survives pickling.
        super().__init__(code, message)
        self.code = _CODE.validate_python(code)
        self.message = message

    def __str__(self) -> str:
        return self.message

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        # Subclasses inherit a cause; a direct subclass must declare one.
        if not isinstance(getattr(cls, "cause", None), ErrorCause):
            raise TypeError(f"{cls.__name__} must set a `cause` class attribute")


class InfraError(MatrixError):
    """Something temporary failed: the sandbox, proxy, provider or framework."""

    cause = ErrorCause.INFRA


class ConfigError(MatrixError):
    """The run was set up wrong: credentials, model, options or budget."""

    cause = ErrorCause.CONFIG


class ScenarioError(MatrixError):
    """The scenario is broken, including its grader."""

    cause = ErrorCause.SCENARIO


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
