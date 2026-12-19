"""Docker implementation of the Sandbox interface.

Each sandbox is one container started from a world's image. The container's
only long-running process is a placeholder, so nothing runs in it except what
agents and graders start through ``exec``.

Three details matter for trust and correctness:

- A timed-out command is killed *inside* the container. Killing only the local
  ``docker exec`` client would leave the command running.
- Files copied in are owned by root, whatever their owner on the host.
- Files copied out are checked before they touch the host: only regular files
  and folders are accepted, and nothing can land outside the target.
"""

import asyncio
import io
import shlex
import shutil
import tarfile
import tempfile
import time
import uuid
from pathlib import Path, PurePosixPath

from matrix.errors import InfraError, ScenarioError
from matrix.sandbox import MAX_OUTPUT_BYTES, ROOT_USER, ExecResult, Limits

DOCKER = "docker"
LABEL = "matrix.sandbox"
"""Every container Matrix starts carries this label, so leftovers can be found."""

CONTROL_TIMEOUT_SECONDS = 600.0
"""Upper bound for Docker's own operations: starting (which may pull the
image), copying and removing."""

_KILL_GRACE_SECONDS = 5.0


class DockerSandbox:
    """A sandbox backed by one Docker container.

    ``image`` must already exist locally, built from the world or pulled on
    purpose: starting a sandbox never downloads anything, so every episode
    runs exactly the image it was given.
    """

    def __init__(self, image: str, limits: Limits | None = None) -> None:
        self.image = image
        self.limits = limits or Limits()
        self.name = f"matrix-{uuid.uuid4().hex[:12]}"
        self._started = False

    async def start(self) -> None:
        if self._started:
            raise RuntimeError(f"sandbox {self.name} is already started")
        limits = self.limits
        args = [
            "run",
            "--detach",
            "--init",
            "--pull",
            "never",
            "--name",
            self.name,
            "--label",
            f"{LABEL}=true",
            "--cpus",
            str(limits.cpus),
            "--memory",
            f"{limits.memory_mb}m",
            "--memory-swap",
            f"{limits.memory_mb}m",
            "--pids-limit",
            str(limits.max_processes),
            *([] if limits.network else ["--network", "none"]),
            "--entrypoint",
            "sleep",
            self.image,
            "infinity",
        ]
        code, _, stderr = await _docker(*args)
        if code != 0:
            await _docker("rm", "--force", self.name)
            raise InfraError(
                "sandbox.start_failed", f"couldn't start {self.image}: {stderr}"
            )
        self._started = True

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
        self._require_started()
        args = [DOCKER, "exec", "--interactive", "--user", user]
        if cwd is not None:
            args += ["--workdir", cwd]
        for key, value in (env or {}).items():
            args += ["--env", f"{key}={value}"]
        # The wrapper reports its PID on stderr's first line, then becomes the
        # command. Docker gives each exec its own process group, so that PID
        # identifies everything the command starts. It also tells a failing
        # command apart from Docker failing to run it at all.
        args += [self.name, "sh", "-c", 'echo "$$" >&2; exec sh -c "$1"', "sh", cmd]

        started = time.monotonic()
        process = await asyncio.create_subprocess_exec(
            *args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        out_pipe, err_pipe, in_pipe = _pipes(process)
        pid_line = asyncio.create_task(err_pipe.readline())
        stdout = asyncio.create_task(_read_tail(out_pipe))
        stdin_writer = asyncio.create_task(_write_stdin(in_pipe, stdin))

        try:
            first = await asyncio.wait_for(pid_line, timeout)
        except TimeoutError as error:
            process.kill()
            await process.wait()
            for task in (stdout, stdin_writer):
                task.cancel()
            raise InfraError(
                "sandbox.exec_timeout",
                f"the sandbox didn't start the command within {timeout:g}s",
            ) from error
        pid = first.decode(errors="replace").strip()

        if not pid.isdigit():
            # Docker couldn't run the command: no wrapper output, only its error.
            rest, _ = await _read_tail(err_pipe)
            await process.wait()
            for task in (stdout, stdin_writer):
                task.cancel()
            message = (first + rest).decode(errors="replace").strip()
            if "unable to find user" in message:
                raise ScenarioError(
                    "sandbox.unknown_user", f"the world has no user {user!r}"
                )
            raise InfraError("sandbox.exec_failed", message or "docker exec failed")

        stderr = asyncio.create_task(_read_tail(err_pipe))
        remaining = max(0.0, timeout - (time.monotonic() - started))
        timed_out = False
        try:
            await asyncio.wait_for(process.wait(), remaining)
        except TimeoutError:
            timed_out = True
            await _docker(
                "exec", "--user", ROOT_USER, self.name, "sh", "-c", f"kill -KILL -{pid}"
            )
            try:
                await asyncio.wait_for(process.wait(), _KILL_GRACE_SECONDS)
            except TimeoutError:
                process.kill()
                await process.wait()

        stdin_writer.cancel()
        out, out_truncated = await stdout
        err, err_truncated = await stderr
        return ExecResult(
            exit_code=process.returncode if process.returncode is not None else -1,
            stdout=out.decode(errors="replace"),
            stderr=err.decode(errors="replace"),
            duration_seconds=time.monotonic() - started,
            timed_out=timed_out,
            truncated=out_truncated or err_truncated,
        )

    async def put(self, local: Path, remote: str) -> None:
        """Copy a local file or folder to exactly ``remote``, owned by root."""
        self._require_started()
        target = _absolute(remote)
        if not local.exists():
            raise FileNotFoundError(local)
        await self._mkdir(target.parent)

        archive = io.BytesIO()
        with tarfile.open(fileobj=archive, mode="w") as tar:
            tar.add(local, arcname=target.name, filter=_owned_by_root)
        code, _, stderr = await _docker(
            "cp", "-", f"{self.name}:{target.parent}", stdin=archive.getvalue()
        )
        if code != 0:
            raise InfraError(
                "sandbox.copy_failed", f"couldn't copy to {target}: {stderr}"
            )

    async def get(self, remote: str, local: Path) -> None:
        """Copy a file or folder from ``remote`` to exactly ``local``.

        ``local`` must not exist yet. Only regular files and folders are
        accepted; anything else in the sandbox fails the copy.
        """
        self._require_started()
        source = _absolute(remote)
        if local.exists():
            raise FileExistsError(local)

        with tempfile.TemporaryDirectory(prefix="matrix-get-") as scratch:
            archive = Path(scratch) / "copy.tar"
            with archive.open("wb") as sink:
                code, stderr = await _docker_to_file(
                    sink, "cp", f"{self.name}:{source}", "-"
                )
            if code != 0:
                if "Could not find the file" in stderr:
                    raise FileNotFoundError(f"{source} doesn't exist in the sandbox")
                raise InfraError(
                    "sandbox.copy_failed", f"couldn't copy {source}: {stderr}"
                )

            extracted = Path(scratch) / "out"
            with tarfile.open(archive) as tar:
                for member in tar.getmembers():
                    if not (member.isfile() or member.isdir()):
                        raise ValueError(
                            f"refusing to copy {member.name!r} out of the sandbox: "
                            "only regular files and folders are allowed"
                        )
                tar.extractall(extracted, filter="data")
            local.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(extracted / source.name, local)

    async def stop(self) -> None:
        if not self._started:
            return
        code, _, stderr = await _docker("rm", "--force", self.name)
        if code != 0 and "No such container" not in stderr:
            raise InfraError(
                "sandbox.stop_failed", f"couldn't remove {self.name}: {stderr}"
            )
        self._started = False

    async def _mkdir(self, path: PurePosixPath) -> None:
        result = await self.exec(
            f"mkdir -p {shlex.quote(str(path))}",
            user=ROOT_USER,
            timeout=CONTROL_TIMEOUT_SECONDS,
        )
        if not result.ok:
            raise InfraError(
                "sandbox.copy_failed", f"couldn't create {path}: {result.stderr}"
            )

    def _require_started(self) -> None:
        if not self._started:
            raise RuntimeError(f"sandbox {self.name} isn't running")


def _absolute(path: str) -> PurePosixPath:
    result = PurePosixPath(path)
    if not result.is_absolute() or ".." in result.parts or result.name == "":
        raise ValueError(f"sandbox paths must be absolute, without '..': {path!r}")
    return result


def _owned_by_root(info: tarfile.TarInfo) -> tarfile.TarInfo:
    info.uid = info.gid = 0
    info.uname = info.gname = "root"
    return info


async def _read_tail(
    stream: asyncio.StreamReader, limit: int = MAX_OUTPUT_BYTES
) -> tuple[bytes, bool]:
    """Read a stream to its end, keeping only its last ``limit`` bytes."""
    kept = bytearray()
    truncated = False
    while chunk := await stream.read(64 * 1024):
        kept += chunk
        if len(kept) > limit:
            del kept[:-limit]
            truncated = True
    return bytes(kept), truncated


async def _write_stdin(writer: asyncio.StreamWriter | None, data: bytes | None) -> None:
    if writer is None:
        return
    try:
        if data:
            writer.write(data)
            await writer.drain()
    except (BrokenPipeError, ConnectionResetError):
        pass  # The command exited without reading all of its input.
    finally:
        writer.close()


async def _docker(
    *args: str, stdin: bytes | None = None, timeout: float = CONTROL_TIMEOUT_SECONDS
) -> tuple[int, str, str]:
    """Run a Docker command; return its exit code, stdout and stderr."""
    try:
        process = await asyncio.create_subprocess_exec(
            DOCKER,
            *args,
            stdin=asyncio.subprocess.PIPE if stdin is not None else None,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except FileNotFoundError as error:
        raise InfraError(
            "sandbox.docker_missing", "the docker CLI isn't installed"
        ) from error
    try:
        out, err = await asyncio.wait_for(process.communicate(stdin), timeout)
    except TimeoutError as error:
        process.kill()
        await process.wait()
        raise InfraError(
            "sandbox.docker_timeout", f"docker {args[0]} took over {timeout:g}s"
        ) from error
    return (
        process.returncode or 0,
        out.decode(errors="replace").strip(),
        err.decode(errors="replace").strip(),
    )


async def _docker_to_file(sink: io.BufferedWriter, *args: str) -> tuple[int, str]:
    """Run a Docker command, streaming its stdout to ``sink``."""
    process = await asyncio.create_subprocess_exec(
        DOCKER, *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    out_pipe, err_pipe, _ = _pipes(process, stdin=False)

    async def copy() -> None:
        while chunk := await out_pipe.read(1024 * 1024):
            sink.write(chunk)

    try:
        async with (
            asyncio.timeout(CONTROL_TIMEOUT_SECONDS),
            asyncio.TaskGroup() as group,
        ):
            group.create_task(copy())
            errors = group.create_task(_read_tail(err_pipe))
        await process.wait()
    except TimeoutError as error:
        process.kill()
        await process.wait()
        raise InfraError("sandbox.docker_timeout", "docker cp timed out") from error
    return process.returncode or 0, errors.result()[0].decode(errors="replace").strip()


def _pipes(
    process: asyncio.subprocess.Process, stdin: bool = True
) -> tuple[asyncio.StreamReader, asyncio.StreamReader, asyncio.StreamWriter | None]:
    if process.stdout is None or process.stderr is None:
        raise RuntimeError("expected piped stdout and stderr")
    if stdin and process.stdin is None:
        raise RuntimeError("expected piped stdin")
    return process.stdout, process.stderr, process.stdin
