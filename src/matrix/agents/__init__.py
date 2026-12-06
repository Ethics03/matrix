"""Agent: works toward a scenario's goal inside a sandbox.

An agent does one thing: work on the goal. It doesn't report how it ended or
what it used. The runner sees timeouts and crashes, and the model proxy's
captures show token usage and why the model stopped, so neither depends on
the agent describing itself.
"""

from typing import Annotated, Protocol

from pydantic import Field

from matrix.records import Frozen
from matrix.sandbox import Sandbox


class ModelAccess(Frozen):
    """How an agent reaches its model: always through Matrix's proxy."""

    base_url: Annotated[str, Field(pattern=r"^https?://")]
    api_key: str
    """A placeholder. The proxy holds the real key, so it never enters the
    sandbox."""
    model: str = Field(min_length=1)


class Agent(Protocol):
    """Anything that can work toward a goal in a sandbox."""

    async def version(self, sandbox: Sandbox) -> str | None:
        """The version that will run, for ``Record.agent_version``.

        Asked before ``run``, so the version is recorded even when the run
        crashes or times out. ``None`` if it can't be determined.
        """
        ...

    async def run(self, goal: str, sandbox: Sandbox, model: ModelAccess | None) -> None:
        """Work on ``goal`` until done.

        Commands in the sandbox run as ``AGENT_USER``. ``model`` is ``None``
        for agents that don't use one, such as the reference and do-nothing
        agents.

        How the run ends decides how it's recorded:

        - Returning normally: the agent completed.
        - Raising a ``MatrixError``: that error's cause is kept. A sandbox
          failure stays infrastructure and bad credentials stay configuration,
          so neither is blamed on the agent.
        - Raising anything else: the agent crashed, and is graded.
        - Running past its time limit: it's cancelled, and is graded.
          Agents must let cancellation propagate.

        Whatever happened, every process the agent started in the sandbox is
        stopped before grading, so graders never see a world still changing.
        """
        ...
