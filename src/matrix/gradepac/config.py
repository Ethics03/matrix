"""``grader.toml``: a scenario's checks, and loading them into a grader.

The file is validated strictly: unknown keys, unknown check types and
duplicate check names are errors, so a typo fails loudly instead of being
silently ignored. A grader's version covers the whole grader folder and the
Matrix version, so any change to either produces a new version.
"""

import tomllib
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Literal, Self

from pydantic import Field, ValidationError, model_validator

import matrix
from matrix.base import Frozen
from matrix.errors import ScenarioError
from matrix.gradepac.command import CommandCheck
from matrix.gradepac.grade import CheckKind, CheckName
from matrix.gradepac.grader import Check, Grader
from matrix.gradepac.rules import RuleCheck
from matrix.ids import content_hash, dir_hash

CONFIG_FILE = "grader.toml"

_UNSUPPORTED_TYPES = {"judge": "judge checks aren't supported yet"}

AbsolutePath = Annotated[str, Field(pattern=r"^/\S")]


class _CheckConfig(Frozen):
    name: CheckName
    kind: CheckKind

    @model_validator(mode="after")
    def _goal_or_guard(self) -> Self:
        if self.kind is CheckKind.MEASURE:
            raise ValueError(
                f"check {self.name!r}: kind must be goal or guard; a command "
                "check reports measures through its results file"
            )
        return self


class CommandCheckConfig(_CheckConfig):
    type: Literal["command"]
    run: str = Field(min_length=1)
    timeout: Annotated[float, Field(gt=0)] = 300.0


class RuleCheckConfig(_CheckConfig):
    type: Literal["rule"]
    rule: Literal["file_exists", "file_contains", "file_matches"]
    path: AbsolutePath
    text: str | None = Field(default=None, min_length=1)
    """For ``file_contains``: the text the file must contain."""
    expected: str | None = None
    """For ``file_matches``: a file in the grader folder the path must equal."""

    @model_validator(mode="after")
    def _params_match_rule(self) -> Self:
        needs = {"file_exists": set(), "file_contains": {"text"}}.get(
            self.rule, {"expected"}
        )
        given = {param for param in ("text", "expected") if getattr(self, param)}
        if given != needs:
            raise ValueError(
                f"check {self.name!r}: rule {self.rule} takes "
                f"{', '.join(sorted(needs)) or 'no extra parameters'}"
            )
        if self.expected is not None:
            relative = PurePosixPath(self.expected)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(
                    f"check {self.name!r}: expected must be a path inside the "
                    "grader folder"
                )
        return self


CheckConfig = Annotated[
    CommandCheckConfig | RuleCheckConfig, Field(discriminator="type")
]


class GraderConfig(Frozen):
    check: list[CheckConfig] = Field(min_length=1)

    @model_validator(mode="before")
    @classmethod
    def _reject_unsupported_types(cls, data: Any) -> Any:
        for entry in data.get("check", []) if isinstance(data, dict) else []:
            reason = isinstance(entry, dict) and _UNSUPPORTED_TYPES.get(
                entry.get("type")
            )
            if reason:
                raise ValueError(reason)
        return data

    @model_validator(mode="after")
    def _unique_names(self) -> Self:
        names = [check.name for check in self.check]
        if len(names) != len(set(names)):
            raise ValueError("check names must be unique")
        return self


def load_grader(folder: Path) -> Grader:
    """Load a scenario's ``grader/`` folder into a grader.

    Any problem with the folder is a ``ScenarioError``: a broken grader is
    never the agent's fault.
    """
    path = folder / CONFIG_FILE
    if not path.is_file():
        raise ScenarioError("grader.missing_config", f"no {CONFIG_FILE} in {folder}")
    try:
        config = GraderConfig.model_validate(tomllib.loads(path.read_text()))
    except (tomllib.TOMLDecodeError, ValidationError) as error:
        raise ScenarioError("grader.bad_config", f"{path}: {error}") from error

    checks: list[Check] = []
    for entry in config.check:
        match entry:
            case CommandCheckConfig():
                checks.append(CommandCheck(entry))
            case RuleCheckConfig():
                if entry.expected and not (folder / entry.expected).is_file():
                    raise ScenarioError(
                        "grader.bad_config",
                        f"check {entry.name!r}: {entry.expected} isn't in {folder}",
                    )
                checks.append(RuleCheck(entry))

    version = content_hash({"grader": dir_hash(folder), "matrix": matrix.__version__})
    return Grader(checks, version)
