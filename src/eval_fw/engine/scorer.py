"""Deprecated LLM attack guard scorer shim (use eval_fw.llm_attacks.scorer)."""

from eval_fw.engine.types import Verdict
from eval_fw.llm_attacks.models import ScorerResult
from eval_fw.llm_attacks.scorer import GuardScorer

__all__ = ["GuardScorer", "ScorerResult", "Verdict"]
