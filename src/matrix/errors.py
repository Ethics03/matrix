"""Errors that know whose fault they are.

Every failure Matrix expects is a ``MatrixError`` carrying an ``ErrorCause``
and a stable code, so the runner can turn it straight into an error outcome.
Raise the subclass for the cause: ``InfraError``, ``ConfigError`` or
``ScenarioError``.

This module depends on nothing else in Matrix, so any module can raise these
errors without creating an import cycle.
"""

from enum import StrEnum
from typing import Annotated, ClassVar

from pydantic import Field, TypeAdapter

ErrorCode = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)*$")]
"""A stable, dotted error identifier such as ``sandbox.start_timeout``."""

UNEXPECTED = "framework.unexpected"
"""The code for an exception Matrix didn't anticipate."""

_CODE = TypeAdapter(ErrorCode)


class ErrorCause(StrEnum):
    """Why an episode couldn't be graded. None of these count against the agent."""

    INFRA = "infra"
    """Something temporary failed: the sandbox, proxy, provider or framework.
    Retrying may succeed."""
    CONFIG = "config"
    """The run was set up wrong: credentials, an unknown model, invalid options
    or an exhausted budget. Retrying won't help until the setup is fixed."""
    SCENARIO = "scenario"
    """The scenario is broken, including its grader failing or timing out."""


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
