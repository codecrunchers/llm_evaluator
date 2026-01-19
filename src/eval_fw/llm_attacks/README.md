# LLM Attacks

This package contains the LLM attack suite implementation. It mirrors the RAG
package layout so LLM-specific logic stays modular and easy to extend.

## Module Layout

- `models.py`: Test case and result models for LLM attacks.
- `loader.py`: JSON/YAML test loading and state tracking.
- `scorer.py`: Guard scorer that classifies target responses.
- `runner.py`: Execution orchestration for LLM attacks.

## Extension Points

- Add new LLM attack fields by extending `TestCase` in `models.py` and updating
  `TestLoader._parse_test_case`.
- Swap scoring behavior by implementing a new scorer class with the same
  `score/ascore` signature as `GuardScorer`.
- Wrap the `TestRunner` to add pre/post processing (e.g., prompt mutation,
  additional logging) without touching the core runner logic.
