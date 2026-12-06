import pickle

import pytest
from pydantic import ValidationError

from matrix.errors import (
    UNEXPECTED,
    ConfigError,
    ErrorCause,
    InfraError,
    MatrixError,
    ScenarioError,
)
from matrix.records import EndReason, error_outcome


@pytest.mark.parametrize(
    ("error_type", "cause"),
    [
        (InfraError, ErrorCause.INFRA),
        (ConfigError, ErrorCause.CONFIG),
        (ScenarioError, ErrorCause.SCENARIO),
    ],
)
def test_each_error_carries_its_cause(
    error_type: type[MatrixError], cause: ErrorCause
) -> None:
    error = error_type("some.code", "what happened")
    assert error.cause is cause
    assert error.code == "some.code"
    assert str(error) == "what happened"


def test_codes_are_validated() -> None:
    with pytest.raises(ValidationError):
        InfraError("SandboxStartTimeout", "bad code")


def test_subclasses_must_declare_a_cause() -> None:
    with pytest.raises(TypeError, match="must set a `cause`"):

        class NoCause(MatrixError):
            pass


def test_subclasses_of_a_cause_inherit_it() -> None:
    class SandboxStartError(InfraError):
        pass

    assert SandboxStartError("sandbox.start_failed", "m").cause is ErrorCause.INFRA


def test_base_error_cant_be_raised_directly() -> None:
    with pytest.raises(TypeError, match="has no cause"):
        MatrixError("some.code", "m")


def test_errors_survive_pickling() -> None:
    # Errors may cross process boundaries when episodes run in parallel.
    error = pickle.loads(pickle.dumps(ConfigError("provider.auth_failed", "bad key")))
    assert isinstance(error, ConfigError)
    assert (error.code, error.message, str(error)) == (
        "provider.auth_failed",
        "bad key",
        "bad key",
    )


def test_matrix_error_becomes_its_own_outcome() -> None:
    outcome = error_outcome(ConfigError("provider.auth_failed", "bad API key"))
    assert outcome.status == "error"
    assert outcome.cause is ErrorCause.CONFIG
    assert outcome.code == "provider.auth_failed"
    assert outcome.message == "bad API key"


def test_unexpected_exceptions_are_never_the_agents_fault() -> None:
    outcome = error_outcome(KeyError("missing"))
    assert outcome.cause is ErrorCause.INFRA
    assert outcome.code == UNEXPECTED
    assert outcome.message == "KeyError: 'missing'"


def test_outcome_keeps_how_the_agent_ended() -> None:
    # The agent finished, then grading broke.
    outcome = error_outcome(
        ScenarioError("grader.timeout", "grader took too long"),
        ended=EndReason.COMPLETED,
    )
    assert outcome.ended is EndReason.COMPLETED
