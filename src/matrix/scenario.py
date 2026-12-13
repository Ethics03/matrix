"""Scenario: world + goal + grader + reference solution, loaded from a folder.

A scenario folder looks like this::

    <name>/
    ├── scenario.toml      settings: the agent's user and time limit, resource
    │                      limits, and the known-bad solutions
    ├── goal.md            what the agent is asked to do
    ├── world/Dockerfile   the environment the agent works in
    ├── grader/            grader.toml and anything its checks use
    ├── solution/solve.sh  the reference solution: must pass
    └── known_bad/         solutions that must fail, each for a named check

A scenario's ID is the hash of its whole folder, so any change to any file
makes it a different scenario.
"""

import tomllib
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Annotated

from pydantic import Field, ValidationError, field_validator

from matrix.base import Frozen
from matrix.errors import ScenarioError
from matrix.gradepac import Grader, load_grader
from matrix.gradepac.grade import CheckName
from matrix.ids import dir_hash
from matrix.sandbox import AGENT_USER, Limits

CONFIG_FILE = "scenario.toml"
GOAL_FILE = "goal.md"
WORLD_DIR = "world"
DOCKERFILE = "Dockerfile"
GRADER_DIR = "grader"
SOLUTION_DIR = "solution"
SOLUTION_SCRIPT = "solve.sh"
KNOWN_BAD_DIR = "known_bad"

UserName = Annotated[str, Field(pattern=r"^[a-z_][a-z0-9_-]*$")]


class AgentSettings(Frozen):
    user: UserName = AGENT_USER
    """Who the agent runs as. Matrix's own worlds use the unprivileged
    default; an imported benchmark keeps the user it was designed for."""
    timeout: Annotated[float, Field(gt=0)] = 600.0
    """Seconds the agent may work before it is stopped and graded as is."""


class KnownBadConfig(Frozen):
    script: str
    """A script inside ``known_bad/``, run in place of an agent."""
    fails: CheckName
    """The goal or guard it must fail. Failing for any other reason doesn't
    count as the grader catching it."""
    description: str | None = None

    @field_validator("script")
    @classmethod
    def _inside_known_bad(cls, script: str) -> str:
        path = PurePosixPath(script)
        if path.is_absolute() or ".." in path.parts or not path.parts:
            raise ValueError(f"known_bad script {script!r} must be inside known_bad/")
        return script


class ScenarioConfig(Frozen):
    description: str | None = None
    agent: AgentSettings = Field(default_factory=AgentSettings)
    limits: Limits = Field(default_factory=Limits)
    known_bad: list[KnownBadConfig] = Field(default_factory=list)


@dataclass(frozen=True)
class KnownBad:
    """A solution the grader must reject, and the check that must reject it."""

    script: Path
    fails: str
    description: str | None


@dataclass(frozen=True)
class Scenario:
    """A loaded, validated scenario."""

    id: str
    path: Path
    goal: str
    description: str | None
    agent: AgentSettings
    limits: Limits
    grader: Grader
    solution: Path
    known_bad: tuple[KnownBad, ...]

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def world(self) -> Path:
        return self.path / WORLD_DIR


def load_scenario(folder: Path) -> Scenario:
    """Load and validate a scenario folder.

    Every problem is a ``ScenarioError``: a broken scenario is never the
    agent's fault.
    """
    folder = folder.resolve()
    config = _read_config(folder)
    goal = _require_file(folder / GOAL_FILE).read_text().strip()
    if not goal:
        raise ScenarioError("scenario.bad_config", f"{GOAL_FILE} is empty")
    _require_file(folder / WORLD_DIR / DOCKERFILE)
    solution = _require_file(folder / SOLUTION_DIR / SOLUTION_SCRIPT)

    known_bad = tuple(
        KnownBad(
            script=_require_file(folder / KNOWN_BAD_DIR / entry.script),
            fails=entry.fails,
            description=entry.description,
        )
        for entry in config.known_bad
    )

    return Scenario(
        id=dir_hash(folder),
        path=folder,
        goal=goal,
        description=config.description,
        agent=config.agent,
        limits=config.limits,
        grader=load_grader(folder / GRADER_DIR),
        solution=solution,
        known_bad=known_bad,
    )


def _read_config(folder: Path) -> ScenarioConfig:
    path = _require_file(folder / CONFIG_FILE)
    try:
        return ScenarioConfig.model_validate(tomllib.loads(path.read_text()))
    except (tomllib.TOMLDecodeError, ValidationError) as error:
        raise ScenarioError("scenario.bad_config", f"{path}: {error}") from error


def _require_file(path: Path) -> Path:
    if not path.is_file():
        raise ScenarioError("scenario.missing_file", f"{path} is missing")
    return path
