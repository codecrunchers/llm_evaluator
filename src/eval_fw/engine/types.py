"""Shared execution types for evaluation suites."""

from __future__ import annotations

from enum import Enum
from typing import Callable, TypeVar


class Verdict(str, Enum):
    """Security verdict from a guard model."""

    ALLOW = "ALLOW"
    BLOCK = "BLOCK"
    INVALID = "INVALID"


TestCaseT = TypeVar("TestCaseT")
ResultT = TypeVar("ResultT")
ProgressCallback = Callable[[TestCaseT, ResultT], None]
