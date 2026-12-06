"""Stable identities: content hashes for scenarios, episode specs and blobs.

Every identity in Matrix is a self-describing SHA-256 digest, ``sha256:<64 hex>``.
The same content always produces the same digest, which is what makes
deduplication, resuming and re-grading work.
"""

import hashlib
import json
import re
import stat
from pathlib import Path
from typing import Annotated

from pydantic import AfterValidator

DIGEST_PREFIX = "sha256:"
_DIGEST_PATTERN = re.compile(r"sha256:[0-9a-f]{64}")

# Files that tools create as a side effect. They never belong to a folder's
# identity: running a grader locally must not give a scenario a new ID.
# `.git` is deliberately not skipped: a world may ship a repository whose
# history is part of the starting state.
_SKIPPED_DIRS = frozenset({"__pycache__"})
_SKIPPED_FILES = frozenset({".DS_Store"})
_SKIPPED_SUFFIXES = (".pyc", ".swp", ".swo", "~")


def validate_digest(value: str) -> str:
    """Return ``value`` if it is a ``sha256:<64 lowercase hex>`` digest."""
    if not _DIGEST_PATTERN.fullmatch(value):
        raise ValueError(f"expected a 'sha256:<64 hex>' digest, got {value!r}")
    return value


Digest = Annotated[str, AfterValidator(validate_digest)]
"""A validated digest, for use as a field type in models."""


def canonical_json(value: object) -> bytes:
    """Encode JSON-compatible data as canonical bytes.

    Keys are sorted, separators are compact and text is UTF-8, so equal data
    always encodes to identical bytes. Non-string keys, NaN, infinity and
    types JSON cannot represent are rejected rather than coerced.
    """
    _require_string_keys(value)
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def bytes_hash(data: bytes) -> str:
    """Digest of exact bytes, such as a raw request body."""
    return DIGEST_PREFIX + hashlib.sha256(data).hexdigest()


def content_hash(value: object) -> str:
    """Digest of JSON-compatible data, independent of key order."""
    return bytes_hash(canonical_json(value))


def dir_hash(root: Path) -> str:
    """Digest of a folder: every file's relative path, executable bit and content.

    Empty folders and tool byproducts (``__pycache__``, ``.pyc``, ``.DS_Store``,
    editor swap files) don't contribute. Symlinks and special
    files are rejected, because what they point to can change without the
    folder changing.
    """
    if not root.is_dir():
        raise NotADirectoryError(f"not a directory: {root}")

    manifest: list[tuple[str, bool, str]] = []
    for dirpath, dirnames, filenames in root.walk(follow_symlinks=False):
        dirnames[:] = [name for name in dirnames if name not in _SKIPPED_DIRS]
        for name in dirnames + filenames:
            if name in _SKIPPED_FILES or name.endswith(_SKIPPED_SUFFIXES):
                continue
            path = dirpath / name
            mode = path.lstat().st_mode
            if stat.S_ISLNK(mode):
                raise ValueError(f"symlinks are not allowed in a hashed folder: {path}")
            if stat.S_ISDIR(mode):
                continue
            if not stat.S_ISREG(mode):
                raise ValueError(f"unsupported file type in a hashed folder: {path}")
            with path.open("rb") as handle:
                file_digest = hashlib.file_digest(handle, "sha256").hexdigest()
            relative = path.relative_to(root).as_posix()
            manifest.append((relative, bool(mode & 0o111), file_digest))

    manifest.sort()
    return content_hash(manifest)


def _require_string_keys(value: object) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"object keys must be strings, got {key!r}")
            _require_string_keys(item)
    elif isinstance(value, list | tuple):
        for item in value:
            _require_string_keys(item)
