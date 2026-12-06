import math
from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from matrix.ids import (
    Digest,
    bytes_hash,
    canonical_json,
    content_hash,
    dir_hash,
    validate_digest,
)


class TestCanonicalJson:
    def test_key_order_does_not_matter(self) -> None:
        assert canonical_json({"b": 1, "a": {"d": 2, "c": 3}}) == canonical_json(
            {"a": {"c": 3, "d": 2}, "b": 1}
        )

    def test_is_compact(self) -> None:
        assert canonical_json({"a": [1, 2], "b": None}) == b'{"a":[1,2],"b":null}'

    def test_keeps_unicode_as_utf8(self) -> None:
        assert canonical_json("héllo") == '"héllo"'.encode()

    @pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
    def test_rejects_non_finite_floats(self, value: float) -> None:
        with pytest.raises(ValueError):
            canonical_json({"x": value})

    def test_rejects_non_string_keys(self) -> None:
        # {1: "a"} would otherwise encode the same as {"1": "a"}.
        with pytest.raises(TypeError):
            canonical_json({1: "a"})

    def test_rejects_nested_non_string_keys(self) -> None:
        with pytest.raises(TypeError):
            canonical_json([{"ok": {2: "b"}}])

    def test_rejects_types_json_cannot_represent(self) -> None:
        with pytest.raises(TypeError):
            canonical_json({"x": {1, 2}})


class TestBytesHash:
    def test_known_vectors(self) -> None:
        assert bytes_hash(b"") == (
            "sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        )
        assert bytes_hash(b"abc") == (
            "sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        )


class TestContentHash:
    def test_is_a_valid_digest(self) -> None:
        assert validate_digest(content_hash({"a": 1}))

    def test_equal_content_gives_equal_hash(self) -> None:
        one = content_hash({"a": 1, "b": [1, 2]})
        assert one == content_hash({"b": [1, 2], "a": 1})

    def test_different_content_gives_different_hash(self) -> None:
        assert content_hash({"a": 1}) != content_hash({"a": 2})
        assert content_hash([1, 2]) != content_hash([2, 1])
        assert content_hash({"a": True}) != content_hash({"a": 1})


class TestDirHash:
    def _write(self, root: Path, files: dict[str, str]) -> Path:
        for rel, text in files.items():
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        return root

    def test_same_files_give_same_hash(self, tmp_path: Path) -> None:
        one = self._write(tmp_path / "one", {"a.txt": "A", "sub/b.txt": "B"})
        two = self._write(tmp_path / "two", {"sub/b.txt": "B", "a.txt": "A"})
        assert dir_hash(one) == dir_hash(two)

    def test_content_change_changes_hash(self, tmp_path: Path) -> None:
        root = self._write(tmp_path, {"a.txt": "A"})
        before = dir_hash(root)
        (root / "a.txt").write_text("changed")
        assert dir_hash(root) != before

    def test_rename_changes_hash(self, tmp_path: Path) -> None:
        root = self._write(tmp_path, {"a.txt": "A"})
        before = dir_hash(root)
        (root / "a.txt").rename(root / "b.txt")
        assert dir_hash(root) != before

    def test_executable_bit_changes_hash(self, tmp_path: Path) -> None:
        root = self._write(tmp_path, {"solve.sh": "echo hi"})
        before = dir_hash(root)
        (root / "solve.sh").chmod(0o755)
        assert dir_hash(root) != before

    def test_empty_folders_do_not_count(self, tmp_path: Path) -> None:
        root = self._write(tmp_path, {"a.txt": "A"})
        before = dir_hash(root)
        (root / "empty").mkdir()
        assert dir_hash(root) == before

    @pytest.mark.parametrize(
        "byproduct",
        [
            "__pycache__/check.cpython-312.pyc",
            "grader/__pycache__/check.cpython-312.pyc",
            "check.pyc",
            ".DS_Store",
            "goal.md.swp",
            "goal.md~",
        ],
    )
    def test_tool_byproducts_do_not_count(self, tmp_path: Path, byproduct: str) -> None:
        root = self._write(tmp_path, {"goal.md": "Do it", "grader/check.py": "x"})
        before = dir_hash(root)
        self._write(root, {byproduct: "noise"})
        assert dir_hash(root) == before

    def test_git_history_counts(self, tmp_path: Path) -> None:
        # A world can ship a repository; its history is part of the start state.
        root = self._write(tmp_path, {"world/repo/.git/HEAD": "ref: main"})
        before = dir_hash(root)
        (root / "world/repo/.git/HEAD").write_text("ref: other")
        assert dir_hash(root) != before

    def test_rejects_symlinks(self, tmp_path: Path) -> None:
        root = self._write(tmp_path, {"a.txt": "A"})
        (root / "link").symlink_to(root / "a.txt")
        with pytest.raises(ValueError, match="symlink"):
            dir_hash(root)

    def test_rejects_symlinked_folders(self, tmp_path: Path) -> None:
        root = self._write(tmp_path / "root", {"a.txt": "A"})
        outside = self._write(tmp_path / "outside", {"b.txt": "B"})
        (root / "link").symlink_to(outside, target_is_directory=True)
        with pytest.raises(ValueError, match="symlink"):
            dir_hash(root)

    def test_rejects_non_directories(self, tmp_path: Path) -> None:
        file = tmp_path / "a.txt"
        file.write_text("A")
        with pytest.raises(NotADirectoryError):
            dir_hash(file)


class TestDigest:
    class Model(BaseModel):
        digest: Digest

    def test_accepts_valid_digest(self) -> None:
        digest = content_hash("x")
        assert self.Model(digest=digest).digest == digest

    @pytest.mark.parametrize(
        "value",
        [
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            "sha256:E3B0C44298FC1C149AFBF4C8996FB92427AE41E4649B934CA495991B7852B855",
            "sha256:abc",
            "md5:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        ],
    )
    def test_rejects_invalid_digests(self, value: str) -> None:
        with pytest.raises(ValidationError):
            self.Model(digest=value)
