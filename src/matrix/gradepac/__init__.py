"""Gradepac: the grading toolkit.

A grader is the set of checks for a scenario. Each check detects one named
failure mode and is a goal, a guard or a measure. Every grade records the
version of the grader that produced it.
"""

from matrix.gradepac.grade import (
    CheckKind,
    CheckName,
    CheckResult,
    EvidenceRef,
    Grade,
    passes,
)

__all__ = [
    "CheckKind",
    "CheckName",
    "CheckResult",
    "EvidenceRef",
    "Grade",
    "passes",
]
