from pathlib import Path

import pytest

from matrix.errors import ScenarioError
from matrix.ids import validate_digest
from matrix.sandbox import AGENT_USER, Limits
from matrix.scenario import load_scenario

SCENARIO_TOML = """
description = "Write a greeting file"

[agent]
timeout = 120

[limits]
memory_mb = 1024

[[known_bad]]
script = "empty_file.sh"
fails = "greeting_written"
description = "creates the file but leaves it empty"
"""

GRADER_TOML = """
[[check]]
name = "greeting_written"
kind = "goal"
type = "rule"
rule = "file_contains"
path = "/app/hello.txt"
text = "Hello, world!"
"""


def write_scenario(root: Path, **overrides: str | None) -> Path:
    """A complete, valid scenario. Pass a file's path to replace its content,
    or ``None`` to leave it out."""
    files: dict[str, str | None] = {
        "scenario.toml": SCENARIO_TOML,
        "goal.md": "Create /app/hello.txt containing 'Hello, world!'.\n",
        "world/Dockerfile": "FROM alpine:3.22\nWORKDIR /app\n",
        "grader/grader.toml": GRADER_TOML,
        "solution/solve.sh": "echo 'Hello, world!' > /app/hello.txt\n",
        "known_bad/empty_file.sh": "touch /app/hello.txt\n",
    }
    files.update(overrides)
    for rel, text in files.items():
        if text is None:
            continue
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


def load_error(folder: Path) -> ScenarioError:
    with pytest.raises(ScenarioError) as info:
        load_scenario(folder)
    return info.value


class TestLoadScenario:
    def test_loads_a_complete_scenario(self, tmp_path: Path) -> None:
        scenario = load_scenario(write_scenario(tmp_path / "hello"))
        assert scenario.name == "hello"
        assert validate_digest(scenario.id)
        assert scenario.goal == "Create /app/hello.txt containing 'Hello, world!'."
        assert scenario.description == "Write a greeting file"
        assert scenario.agent.timeout == 120
        assert scenario.limits.memory_mb == 1024
        assert scenario.world == tmp_path / "hello" / "world"
        assert scenario.solution.name == "solve.sh"
        assert len(scenario.grader.checks) == 1
        [bad] = scenario.known_bad
        assert (bad.script.name, bad.fails) == ("empty_file.sh", "greeting_written")

    def test_defaults(self, tmp_path: Path) -> None:
        scenario = load_scenario(write_scenario(tmp_path, **{"scenario.toml": ""}))
        assert scenario.agent.user == AGENT_USER
        assert scenario.agent.timeout == 600
        assert scenario.limits == Limits()
        assert scenario.known_bad == ()

    def test_imported_scenarios_can_run_the_agent_as_root(self, tmp_path: Path) -> None:
        folder = write_scenario(
            tmp_path, **{"scenario.toml": '[agent]\nuser = "root"\n'}
        )
        assert load_scenario(folder).agent.user == "root"

    def test_same_folder_gives_same_id(self, tmp_path: Path) -> None:
        one = load_scenario(write_scenario(tmp_path / "one"))
        two = load_scenario(write_scenario(tmp_path / "two"))
        assert one.id == two.id

    @pytest.mark.parametrize(
        "changed",
        [
            "goal.md",
            "world/Dockerfile",
            "grader/grader.toml",
            "solution/solve.sh",
            "known_bad/empty_file.sh",
        ],
    )
    def test_any_change_gives_a_new_id(self, tmp_path: Path, changed: str) -> None:
        folder = write_scenario(tmp_path)
        before = load_scenario(folder).id
        path = folder / changed
        path.write_text(path.read_text() + "\n# changed\n")
        assert load_scenario(folder).id != before

    @pytest.mark.parametrize(
        "missing",
        [
            "scenario.toml",
            "goal.md",
            "world/Dockerfile",
            "solution/solve.sh",
            "known_bad/empty_file.sh",
        ],
    )
    def test_missing_files_are_scenario_errors(
        self, tmp_path: Path, missing: str
    ) -> None:
        error = load_error(write_scenario(tmp_path, **{missing: None}))
        assert error.code == "scenario.missing_file"
        assert missing in error.message

    def test_grader_problems_surface_as_scenario_errors(self, tmp_path: Path) -> None:
        error = load_error(write_scenario(tmp_path, **{"grader/grader.toml": None}))
        assert error.code == "grader.missing_config"

    def test_empty_goal_is_a_scenario_error(self, tmp_path: Path) -> None:
        error = load_error(write_scenario(tmp_path, **{"goal.md": "  \n"}))
        assert error.code == "scenario.bad_config"

    @pytest.mark.parametrize(
        ("toml", "message"),
        [
            ("[scenario\n", "Expected"),  # invalid TOML
            ("[agent]\ntimout = 60\n", "timout"),  # unknown key, e.g. a typo
            ("[agent]\nuser = 'Agent User'\n", "user"),
            ("[agent]\ntimeout = 0\n", "timeout"),
            ("[limits]\nnetwork = 'yes'\n", "network"),
            (
                '[[known_bad]]\nscript = "../solution/solve.sh"\nfails = "x"\n',
                "inside known_bad/",
            ),
            ('[[known_bad]]\nscript = "a.sh"\nfails = "Not A Name"\n', "fails"),
            ('[[known_bad]]\nscript = "a.sh"\n', "fails"),
        ],
    )
    def test_invalid_config_is_a_scenario_error(
        self, tmp_path: Path, toml: str, message: str
    ) -> None:
        error = load_error(write_scenario(tmp_path, **{"scenario.toml": toml}))
        assert error.code == "scenario.bad_config"
        assert message in error.message
