"""Building blocks shared by all Matrix data types."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, Strict

FiniteNumber = Annotated[float, Strict(), Field(allow_inf_nan=False)]
"""A finite int or float. Booleans, strings, NaN and infinity are rejected."""

Count = Annotated[int, Field(ge=0)]
"""A whole number that can't be negative."""


class Frozen(BaseModel):
    """Base for Matrix data: immutable, and unknown fields are an error."""

    model_config = ConfigDict(frozen=True, extra="forbid")
