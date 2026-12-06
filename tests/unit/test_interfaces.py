"""The interfaces are protocols: these tests pin their data types, and the
fakes below must type-check against them."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from matrix.agents import Agent, ModelAccess
from matrix.sandbox import AGENT_USER, ExecResult, Limits, Sandbox


class FakeSandbox:
    """In-memory sandbox: records commands and returns success."""

    def __init__(self) -> None:
        self.commands: list[tuple[str, str]] = []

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
        self.commands.append((user, cmd))
        return ExecResult(exit_code=0, stdout="", stderr="", duration_seconds=0.0)

    async def put(self, local: Path, remote: str) -> None:
        pass

    async def get(self, remote: str, local: Path) -> None:
        pass

    async def stop(self) -> None:
        pass


class EchoAgent:
    async def version(self, sandbox: Sandbox) -> str | None:
        return "0.0.1"

    async def run(self, goal: str, sandbox: Sandbox, model: ModelAccess | None) -> None:
        await sandbox.exec(f"echo {goal!r}", user=AGENT_USER, timeout=5)


async def test_fakes_satisfy_the_protocols() -> None:
    fake = FakeSandbox()
    sandbox: Sandbox = fake
    agent: Agent = EchoAgent()
    assert await agent.version(sandbox) == "0.0.1"
    await agent.run("hello", sandbox, None)
    assert fake.commands == [(AGENT_USER, "echo 'hello'")]


class TestExecResult:
    def test_ok_needs_zero_exit_and_no_timeout(self) -> None:
        assert ExecResult(exit_code=0, stdout="", stderr="", duration_seconds=1).ok
        assert not ExecResult(exit_code=1, stdout="", stderr="", duration_seconds=1).ok
        assert not ExecResult(
            exit_code=0, stdout="", stderr="", duration_seconds=1, timed_out=True
        ).ok

    def test_rejects_negative_duration(self) -> None:
        with pytest.raises(ValidationError):
            ExecResult(exit_code=0, stdout="", stderr="", duration_seconds=-1)


class TestLimits:
    def test_defaults_have_no_internet(self) -> None:
        assert Limits().network is False

    def test_limits_processes_by_default(self) -> None:
        assert Limits().max_processes > 0

    @pytest.mark.parametrize("field", ["cpus", "memory_mb", "max_processes"])
    def test_rejects_non_positive_resources(self, field: str) -> None:
        with pytest.raises(ValidationError):
            Limits.model_validate({field: 0})


class TestModelAccess:
    def test_accepts_proxy_url(self) -> None:
        access = ModelAccess(
            base_url="http://proxy:8080", api_key="placeholder", model="model-a"
        )
        assert access.model == "model-a"

    def test_rejects_non_http_url(self) -> None:
        with pytest.raises(ValidationError):
            ModelAccess(base_url="proxy:8080", api_key="placeholder", model="m")
