"""Deprecated LLM attack runner shim (use eval_fw.llm_attacks.runner)."""

from eval_fw.llm_attacks.models import RunResult, TestResult
from eval_fw.llm_attacks.runner import TestRunner

__all__ = ["RunResult", "TestResult", "TestRunner"]
