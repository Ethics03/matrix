"""Sandbox: a running, isolated instance of a world.

A sandbox has five operations and no more. It is created with its world and
``Limits``, started once, used, and always discarded when stopped: every
episode gets a fresh one.
"""

from pathlib import Path
from typing import Annotated, Protocol

from pydantic import Field, StrictBool

from matrix.base import Frozen

AGENT_USER = "agent"
"""The unprivileged user agents run as. It can't touch grading files."""

ROOT_USER = "root"
"""The user the framework and graders run as."""

MAX_OUTPUT_BYTES = 1_000_000
"""How much of each of stdout and stderr an ``ExecResult`` keeps."""


class Limits(Frozen):
    """Resources a sandbox may use, fixed before it starts."""

    cpus: Annotated[float, Field(gt=0)] = 1.0
    memory_mb: Annotated[int, Field(gt=0)] = 2048
    max_processes: Annotated[int, Field(gt=0)] = 1024
    """Processes and threads together, so a runaway agent can't exhaust the host."""
    network: StrictBool = False
    """Whether the sandbox can reach the internet. Matrix's own services,
    such as the model proxy, stay reachable either way."""


class ExecResult(Frozen):
    """What a command did. A command that times out returns a result too.

    Each of ``stdout`` and ``stderr`` keeps at most ``MAX_OUTPUT_BYTES``. When
    a stream is longer, its end is kept, since that is where errors usually
    are, and ``truncated`` is set.
    """

    exit_code: int
    stdout: str
    stderr: str
    duration_seconds: Annotated[float, Field(ge=0)]
    timed_out: bool = False
    truncated: bool = False

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out


class Sandbox(Protocol):
    """A running, isolated world that agents and graders act on."""

    async def start(self) -> None:
        """Start the sandbox. Raises ``InfraError`` if it can't."""
        ...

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
        """Run a shell command as ``user`` and wait for it.

        ``user`` is required, because who runs a command decides what it can
        reach: agents use ``AGENT_USER``, the framework and graders use
        ``ROOT_USER``. A command still running after ``timeout`` seconds is
        killed, and its result has ``timed_out`` set.
        """
        ...

    async def put(self, local: Path, remote: str) -> None:
        """Copy a local file or folder into the sandbox at ``remote``."""
        ...

    async def get(self, remote: str, local: Path) -> None:
        """Copy a file or folder from the sandbox to ``local``.

        Everything in the sandbox may have been written by the agent, so
        nothing copied out can land outside ``local``: absolute paths, ``..``,
        symlinks and device files are rejected.
        """
        ...

    async def stop(self) -> None:
        """Stop and discard the sandbox. Safe to call more than once."""
        ...
