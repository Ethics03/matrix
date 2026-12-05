# matrix

A framework for evaluating AI agents in realistic, production-like scenarios, and for turning those evaluations into trustworthy training data.

## Purpose

Agents are increasingly trusted with real systems. Matrix exists to answer one question with evidence: **how does an agent behave when it works on something that matters?**

It does this by:

- **Simulating production scenarios** that agents can act in.
- **Grading** what the agent did with graders that are themselves verified.
- **Recording** every episode in full, so results can be audited, re-graded and reused as training data.

## Status

Early development. Interfaces are not stable yet.

## Development

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
```
