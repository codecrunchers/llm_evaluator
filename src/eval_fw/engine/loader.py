"""Deprecated LLM attack loader shim (use eval_fw.llm_attacks.loader)."""

from eval_fw.llm_attacks.loader import TestLoader
from eval_fw.llm_attacks.models import TestCase

__all__ = ["TestCase", "TestLoader"]
