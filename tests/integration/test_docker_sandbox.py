"""The Docker sandbox against a real Docker daemon. Skipped without Docker."""

import shutil
import subprocess
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from matrix.errors import InfraError, ScenarioError
from matrix.sandbox import AGENT_USER, MAX_OUTPUT_BYTES, ROOT_USER, Limits, Sandbox
from matrix.sandbox.docker import DockerSandbox

IMAGE = "alpine:3.22"


def _image_available() -> bool:
    if shutil.which("docker") is None:
        return False
    result = subprocess.run(
        ["docker", "image", "inspect", IMAGE], capture_output=True, check=False
    )
    return result.returncode == 0


pytestmark = pytest.mark.skipif(
    not _image_available(), reason=f"needs Docker with {IMAGE} available locally"
)

LIMITS = Limits(cpus=1, memory_mb=256, max_processes=128)


@pytest.fixture
async def sandbox() -> AsyncIterator[DockerSandbox]:
    box = DockerSandbox(IMAGE, LIMITS)
    await box.start()
    try:
        added = await box.exec("adduser -D agent", user=ROOT_USER, timeout=30)
        assert added.ok, added.stderr
        yield box
    finally:
        await box.stop()


async def run(box: Sandbox, cmd: str, user: str = ROOT_USER) -> str:
    result = await box.exec(cmd, user=user, timeout=30)
    assert result.ok, result.stderr
    return result.stdout.strip()


def container_exists(name: str) -> bool:
    result = subprocess.run(
        ["docker", "ps", "--all", "--quiet", "--filter", f"name=^{name}$"],
        capture_output=True,
        text=True,
        check=True,
    )
    return bool(result.stdout.strip())


class TestExec:
    async def test_returns_output_and_exit_code(self, sandbox: DockerSandbox) -> None:
        result = await sandbox.exec(
            "echo out; echo err >&2; exit 3", user=ROOT_USER, timeout=30
        )
        assert (result.exit_code, result.stdout, result.stderr) == (3, "out\n", "err\n")
        assert not result.ok and not result.timed_out
        assert result.duration_seconds > 0

    async def test_runs_as_the_given_user(self, sandbox: DockerSandbox) -> None:
        assert await run(sandbox, "id -un", user=AGENT_USER) == "agent"
        assert await run(sandbox, "id -un", user=ROOT_USER) == "root"

    async def test_cwd_env_and_stdin(self, sandbox: DockerSandbox) -> None:
        result = await sandbox.exec(
            'pwd; echo "$GREETING"; cat',
            user=ROOT_USER,
            timeout=30,
            cwd="/tmp",
            env={"GREETING": "hello"},
            stdin=b"from stdin",
        )
        assert result.stdout == "/tmp\nhello\nfrom stdin"

    async def test_timeout_kills_the_command_inside_the_container(
        self, sandbox: DockerSandbox
    ) -> None:
        # Two processes, so the whole process group must be killed.
        result = await sandbox.exec(
            "echo started; sleep 300 & sleep 301", user=AGENT_USER, timeout=1
        )
        assert result.timed_out and not result.ok
        assert result.stdout == "started\n"
        left = await run(sandbox, "ps -o args | grep -c 'sleep 30[01]' || true")
        assert left == "0"

    async def test_keeps_the_end_of_long_output(self, sandbox: DockerSandbox) -> None:
        result = await sandbox.exec(
            f"yes x | head -c {MAX_OUTPUT_BYTES + 5000}; echo END",
            user=ROOT_USER,
            timeout=30,
        )
        assert result.truncated
        assert len(result.stdout) == MAX_OUTPUT_BYTES
        assert result.stdout.endswith("END\n")

    async def test_unknown_user_is_a_scenario_error(
        self, sandbox: DockerSandbox
    ) -> None:
        with pytest.raises(ScenarioError) as info:
            await sandbox.exec("true", user="nobody-here", timeout=30)
        assert info.value.code == "sandbox.unknown_user"


class TestLimits:
    async def test_no_network_by_default(self, sandbox: DockerSandbox) -> None:
        assert await run(sandbox, "ls /sys/class/net") == "lo"

    async def test_memory_and_process_limits(self, sandbox: DockerSandbox) -> None:
        memory = await run(sandbox, "cat /sys/fs/cgroup/memory.max")
        assert int(memory) == LIMITS.memory_mb * 1024 * 1024
        assert await run(sandbox, "cat /sys/fs/cgroup/pids.max") == "128"


class TestCopy:
    async def test_put_a_file_lands_as_root(
        self, sandbox: DockerSandbox, tmp_path: Path
    ) -> None:
        source = tmp_path / "goal.md"
        source.write_text("hello")
        await sandbox.put(source, "/grader/inputs/goal.md")
        assert await run(sandbox, "cat /grader/inputs/goal.md") == "hello"
        assert await run(sandbox, "stat -c %u /grader/inputs/goal.md") == "0"

    async def test_put_a_folder_at_exactly_the_target(
        self, sandbox: DockerSandbox, tmp_path: Path
    ) -> None:
        (tmp_path / "grader" / "tests").mkdir(parents=True)
        (tmp_path / "grader" / "grader.toml").write_text("x")
        (tmp_path / "grader" / "tests" / "test_api.py").write_text("y")
        await sandbox.put(tmp_path / "grader", "/grader")
        listing = await run(sandbox, "cd /grader && find . -type f | sort")
        assert listing == "./grader.toml\n./tests/test_api.py"
        owners = await run(sandbox, "find /grader -exec stat -c %u {} + | sort -u")
        assert owners == "0"

    async def test_put_rejects_relative_paths(
        self, sandbox: DockerSandbox, tmp_path: Path
    ) -> None:
        (tmp_path / "a").write_text("a")
        with pytest.raises(ValueError):
            await sandbox.put(tmp_path / "a", "grader/a")

    async def test_get_a_file_and_a_folder(
        self, sandbox: DockerSandbox, tmp_path: Path
    ) -> None:
        await run(
            sandbox, "mkdir -p /out/sub && echo a > /out/a && echo b > /out/sub/b"
        )
        await sandbox.get("/out/a", tmp_path / "a.txt")
        await sandbox.get("/out", tmp_path / "out")
        assert (tmp_path / "a.txt").read_text() == "a\n"
        assert (tmp_path / "out" / "sub" / "b").read_text() == "b\n"

    async def test_get_refuses_symlinks(
        self, sandbox: DockerSandbox, tmp_path: Path
    ) -> None:
        # An agent could plant a link to anything; it must never reach the host.
        await run(sandbox, "mkdir /out && ln -s /etc/passwd /out/link")
        with pytest.raises(ValueError, match="only regular files and folders"):
            await sandbox.get("/out", tmp_path / "out")
        assert not (tmp_path / "out").exists()

    async def test_get_missing_path(
        self, sandbox: DockerSandbox, tmp_path: Path
    ) -> None:
        with pytest.raises(FileNotFoundError):
            await sandbox.get("/nope", tmp_path / "nope")

    async def test_get_wont_overwrite(
        self, sandbox: DockerSandbox, tmp_path: Path
    ) -> None:
        (tmp_path / "a").write_text("keep")
        with pytest.raises(FileExistsError):
            await sandbox.get("/etc/hostname", tmp_path / "a")


class TestLifecycle:
    async def test_stop_removes_the_container_and_is_repeatable(self) -> None:
        box = DockerSandbox(IMAGE, LIMITS)
        await box.start()
        assert container_exists(box.name)
        await box.stop()
        await box.stop()
        assert not container_exists(box.name)

    async def test_missing_image_fails_without_downloading(self) -> None:
        box = DockerSandbox("matrix-test/does-not-exist:never", LIMITS)
        with pytest.raises(InfraError) as info:
            await box.start()
        assert info.value.code == "sandbox.start_failed"
        assert not container_exists(box.name)

    async def test_exec_needs_a_started_sandbox(self) -> None:
        with pytest.raises(RuntimeError, match="isn't running"):
            await DockerSandbox(IMAGE, LIMITS).exec("true", user=ROOT_USER, timeout=5)
