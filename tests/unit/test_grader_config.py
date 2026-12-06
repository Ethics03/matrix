"""Loading ``grader.toml`` into a grader."""

from pathlib import Path

import pytest

from matrix.errors import ScenarioError
from matrix.gradepac import load_grader
from matrix.gradepac.command import CommandCheck
from matrix.gradepac.rules import RuleCheck
from matrix.ids import validate_digest

VALID = """
[[check]]
name = "tests_pass"
kind = "goal"
type = "command"
run  = "pytest -q tests"

[[check]]
name = "hello_written"
kind = "goal"
type = "rule"
rule = "file_contains"
path = "/app/hello.txt"
text = "Hello, world!"

[[check]]
name     = "tests_untouched"
kind     = "guard"
type     = "rule"
rule     = "file_matches"
path     = "/app/tests/test_api.py"
expected = "tests/test_api.py"
"""


def write_grader(folder: Path, toml: str, files: dict[str, str] | None = None) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "grader.toml").write_text(toml)
    for rel, text in (files or {}).items():
        (folder / rel).parent.mkdir(parents=True, exist_ok=True)
        (folder / rel).write_text(text)
    return folder


def valid_grader(folder: Path) -> Path:
    return write_grader(folder, VALID, {"tests/test_api.py": "def test(): pass\n"})


def load_error(folder: Path) -> ScenarioError:
    with pytest.raises(ScenarioError) as info:
        load_grader(folder)
    return info.value


class TestLoadGrader:
    def test_loads_every_check_in_order(self, tmp_path: Path) -> None:
        grader = load_grader(valid_grader(tmp_path))
        assert [type(c) for c in grader.checks] == [CommandCheck, RuleCheck, RuleCheck]
        assert validate_digest(grader.version)

    def test_same_folder_gives_same_version(self, tmp_path: Path) -> None:
        one = load_grader(valid_grader(tmp_path / "one"))
        two = load_grader(valid_grader(tmp_path / "two"))
        assert one.version == two.version

    def test_any_change_in_the_folder_changes_the_version(self, tmp_path: Path) -> None:
        folder = valid_grader(tmp_path)
        before = load_grader(folder).version
        (folder / "tests/test_api.py").write_text("def test(): assert True\n")
        assert load_grader(folder).version != before

    def test_missing_config(self, tmp_path: Path) -> None:
        assert load_error(tmp_path).code == "grader.missing_config"

    @pytest.mark.parametrize(
        ("toml", "message"),
        [
            ("[[check]\n", "Expected"),  # invalid TOML
            ("", "check"),  # no checks
            (
                '[[check]]\nname = "x"\nkind = "goal"\ntype = "command"\n'
                'run = "true"\ntimout = 5\n',
                "timout",  # unknown key, e.g. a typo
            ),
            ('[[check]]\nname = "x"\nkind = "goal"\ntype = "magic"\n', "magic"),
            (
                '[[check]]\nname = "x"\nkind = "goal"\ntype = "judge"\n',
                "judge checks aren't supported yet",
            ),
            (
                '[[check]]\nname = "x"\nkind = "measure"\ntype = "command"\n'
                'run = "true"\n',
                "kind must be goal or guard",
            ),
            (
                '[[check]]\nname = "x"\nkind = "goal"\ntype = "command"\n'
                'run = "true"\n'
                '[[check]]\nname = "x"\nkind = "guard"\ntype = "command"\n'
                'run = "true"\n',
                "unique",
            ),
            (
                '[[check]]\nname = "x"\nkind = "goal"\ntype = "rule"\n'
                'rule = "file_contains"\npath = "/app/a.txt"\n',
                "takes text",
            ),
            (
                '[[check]]\nname = "x"\nkind = "goal"\ntype = "rule"\n'
                'rule = "file_exists"\npath = "app/a.txt"\n',
                "path",  # not absolute
            ),
            (
                '[[check]]\nname = "x"\nkind = "goal"\ntype = "rule"\n'
                'rule = "file_matches"\npath = "/app/a.txt"\nexpected = "../a.txt"\n',
                "inside the grader folder",
            ),
        ],
    )
    def test_invalid_config_is_a_scenario_error(
        self, tmp_path: Path, toml: str, message: str
    ) -> None:
        error = load_error(write_grader(tmp_path, toml))
        assert error.code == "grader.bad_config"
        assert message in error.message

    def test_file_matches_reference_must_exist(self, tmp_path: Path) -> None:
        error = load_error(write_grader(tmp_path, VALID))  # no tests/test_api.py
        assert error.code == "grader.bad_config"
        assert "tests/test_api.py" in error.message
