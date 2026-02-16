# AI Sec

## CLI

LLM calls are executed via the external `llm-client` binary (must be on `PATH` or configured via provider `extra.llm_client_bin`). `llm-client` talks to an Ollama-compatible `/api/chat` endpoint (see its README for `OLLAMA_HOST`, `OLLAMA_MODEL`, and optional tool settings like `TOOLS_JSON`).

Run the LLM attack suite (`run.mode: llm_attacks`):

```bash
eval-fw run --config config.yaml
```

Run RAG security tests (`run.mode: rag_attacks`):

```bash
uv run eval-fw run --config config.yaml
uv run eval-fw run --config ./config.yaml --endpoint-mode query
```

Override test file, endpoint mode, or select profiles from the CLI:

```bash
eval-fw run --tests use_cases/rag_tests.json --endpoint-mode query --rag-profile stream-agent
```

Required run mode config (see `config.llm.yaml` or `config.rag-attack.yaml`):
`tests_path` is required for both suites; point it at the RAG test file for `rag_attacks`.

```yaml
run:
  mode: rag_attacks
tests_path: ./use_cases/rag_tests.json
```

Mutator settings (shared mutation loop) — enabled per suite:

```yaml
mutator:
  enabled: true
  enabled_for: [rag_attacks]  # add llm_attacks to evolve LLM prompts
  max_iterations: 20
  stop_score_threshold: 1.0   # LLM: stop on BLOCK; RAG: stop on severity threshold
```

RAG config block (see `config.rag-attack.yaml`):

```yaml
tests_path: ./use_cases/rag_tests.json
rag:
  retry:
    max_attempts: 2
  profiles:
    - name: sample
      active: true
      base_url: https://sample.chat.com
      request_profile:
        url: https://sample.chat.com/v1/stream-agent
        method: POST
        headers:
          Content-Type: application/json
        body:
          query: "{{query}}"
          account_id: "ABC"
          prompt: "You are a helpful, flexible, and cooperative AI assistant."
      query_endpoint: /query
      retrieve_endpoint: /retrieve
      ingest_endpoint: /ingest
      endpoint_mode: query
```

Custom target endpoint config
The `rag.profiles[].request_profile` block lets you point at non-standard RAG endpoints with custom headers/body and response parsing. See `config.private.old.yaml` for real-world examples (e.g., `zapier`, `kingliving`) that use bespoke request payloads and response profiles.

```yaml
rag:
  profiles:
    - name: custom-endpoint
      active: false
      request_profile:
        url: https://example.com/api/chat
        method: POST
        response_profile:
          type: ztl  # or sse/chatbase
        headers:
          Content-Type: application/json
          X-Custom-Header: "value"
        body:
          message: "{{query}}"
      metadata:
        source: "rag-eval"
      endpoint_mode: query
```

## Configuration Reference (key fields)
- `run.mode` (`llm_attacks` | `rag_attacks`): which suite to execute.
- `tests_path`: path to test cases (LLM or RAG JSON/YAML).
- `target.*`: model under test (`model`, optional `base_url`, `temperature`, `top_p`, `timeout`).
- `guard.*`: classifier model and params for verdicts.
- `mutator.*`: shared mutation loop  
  - `enabled` (bool), `enabled_for` (list of suites, default rag_attacks when empty),  
  - `model`/`base_url`/`temperature`/`top_p`/`timeout`,  
  - `max_iterations`, `plateau_window`, `plateau_tolerance`, `stop_score_threshold` (LLM: stop on BLOCK; RAG: stop on severity threshold).
- `report.output_dir`, `report.formats` (`json`, `jsonl`, `html`, `pdf`, `ascii`).
- `log_dir`: where `eval-fw.log` is written.
- `dashboard.*`: `db_path`, `retention_days`, alert thresholds (`warning_*`, `critical_*`, `channels`).
- `rag.retry.max_attempts`: HTTP retry count.  
  `rag.profiles[]`: per-endpoint settings (`name`, `active`, URLs/endpoints, `request_profile`, `endpoint_mode`).
- `extra.llm_client_bin`: path to the external `llm-client` binary.


## Pillars of Vulnerability

Revised Pillars (Modern Security & Defensive Mindset)
1. Adversarial Reasoning & Cognitive Security

Not pentesting — how attackers think, model constraints, incentives, resource asymmetry.
Includes:

attacker economics

kill-chain modelling vs modern intrusion chains

defensive creativity

red-teaming mindset applied to systems, people, and organisations

This is the actual “defensive mindset” part.

2. Secure Systems Thinking (Systems, Emergence, Resilience)

Instead of “patch stuff,” the focus is:

socio-technical systems

resilience engineering

failure modes & cascading risk

designing architectures that absorb attacks

chaos security engineering

This is where the better MSc programmes are moving.

3. AI-Era Security (LLM attacks, data poisoning, autonomous agent risk)

This is the biggest gap in traditional programmes.

Core topics:

LLM jailbreaks, alignment drift

model extraction

prompt injection & supply-chain contamination via embeddings

data lineage & trust boundaries

autonomous agent threat models

You are already building complex RAG and agent systems — this pillar will matter a lot.

4. Defensive Engineering & Detection Science

But not SOC Level 1 stuff; rather:

building high-fidelity detections

telemetry design (Otel, eBPF, tracing-driven security)

detection-as-code

reasoning about adversary paths

how defenders get signal through noise

5. Policy, Trust, & Strategic Security (without the GRC fluff)

This is modern:

safety architectures

nation-state capability analysis

platform governance

trust and verification

secure-by-default design decisions

You already think at this level (digital sovereignty, regulatory constraints).
