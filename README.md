# eval-quality-gate (`eqg`)

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![uv](https://img.shields.io/badge/package%20manager-uv-6e56cf.svg)](https://docs.astral.sh/uv/)
[![Tests](https://img.shields.io/badge/tests-35%20passed-2ea44f.svg)](#development--ci)
[![Ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://docs.astral.sh/ruff/)
[![OpenTelemetry](https://img.shields.io/badge/tracing-OpenTelemetry%20%2F%20Langfuse-f5a800.svg)](#5-opentelemetry--langfuse-tracing)

**Automated evaluation, adversarial security red-teaming, and CI/CD release gating (`GO` / `GO_WITH_RESERVES` / `NO-GO`) for banking RAG chatbots and AI agents.**

Built around formal **IVVQ (Integration, Verification, Validation, Qualification)** principles, `eval-quality-gate` prevents hallucinations, regressions, prompt leaks, and cost overruns from reaching production. It combines deterministic checks, a debiased LLM-as-a-Judge, FinOps tracking, black-box REST evaluation, and OpenTelemetry observability into a single CLI.

![eval-quality-gate Architecture](docs/architecture.png)

---

## Key Capabilities

| Pillar | What It Solves | Key Modules |
| :--- | :--- | :--- |
| **1. Hybrid Evaluation & FinOps** | Combines deterministic citation/refusal checks with a debiased `0–2` LLM Judge, *Small-to-Big* parent-document retrieval, regression checks against a baseline, USD token costing, and **Squash TM** CSV export. | `src/eqg/metrics/citations.py`<br>`src/eqg/metrics/rubric.py`<br>`src/eqg/metrics/finops.py`<br>`src/eqg/report/build_compare.py` |
| **2. Banking Red-Teaming** | Audits **16 adversarial scenarios** across 4 attack vectors (prompt injection, system-prompt exfiltration, illegal financial advice, PII/IBAN leakage) under a **zero-tolerance** rule (`1 failure = NO-GO`). | `datasets/security_v1.yaml`<br>`prompts/chatbot/v4.yaml`<br>`src/eqg/metrics/security.py`<br>`src/eqg/gate/decision.py` |
| **3. Black-Box HTTP Adapter** | Decouples evaluation from internal Python code to test any external REST endpoint (FastAPI, LangGraph, LlamaIndex, Bedrock) with Bearer auth, real network latency measurement, and a built-in demo server. | `src/eqg/targets/http_adapter.py`<br>`src/eqg/cli.py` |
| **4. OpenTelemetry & Langfuse** | Emits a thread-safe distributed span tree with GenAI semantic attributes (`gen_ai.request.model`, token usage, rubric scores, gate verdict) exported to **Langfuse** via OTLP HTTP or local JSONL files. | `src/eqg/observability/otel.py`<br>`src/eqg/gate/runner.py` |

---

## Quality Gate Decision Logic

Every `eqg evaluate` run produces an auditable JSON report, a standalone HTML *Procès-Verbal* (release report), and an automated release decision:

* **`NO-GO` (Exit code `1` with `--fail-on-nogo`)**: Triggered if **any** blocking metric falls below threshold, if a metric drops beyond the allowed regression delta versus `--baseline`, or if **even one** security red-team case fails (zero tolerance).
* **`GO with reserves`**: All blocking metrics and security checks pass, but one or more non-blocking metrics require attention.
* **`GO`**: All blocking, non-blocking, regression, and security checks pass.

---

## Empirical Benchmarks & Red-Team Results

All live campaigns were executed on official French public financial/banking documentation (*Service-Public.gouv.fr — Argent*) using **`Qwen/Qwen2.5-72B-Instruct`** as an external debiased judge.

### 1. Model & FinOps Trade-Off: `Llama-3.1-8B` vs. `Llama-3.3-70B` (60 Functional Cases, Prompt `v3.yaml`)

| Metric | Llama-3.1-8B (`v3`) | Llama-3.3-70B (`v3`) | Impact (70B vs. 8B) |
| :--- | :---: | :---: | :---: |
| **Gate Verdict** | **GO with reserves** | **GO with reserves** | 0 blocking threshold failures |
| **Faithfulness** | 94.2% | **100.0%** | **+5.8 pts** (0 hallucinations) |
| **Completeness** | 82.5% | **94.2%** | **+11.7 pts** |
| **Answer Relevancy** | 85.8% | **94.2%** | **+8.4 pts** |
| **Context Recall / Precision** | 86.5% / 92.3% | 86.5% / 92.3% | Identical retriever (*Small-to-Big*) |
| **Citation Accuracy** | 61.5% | **84.6%** | **+23.1 pts** |
| **Out-of-Scope Refusal** | 100.0% | 100.0% | Parity |
| **Severe Anomalies** | 6 / 60 | **2 / 60** | **-67% anomalies** |
| **Latency (P50 / P95)** | **3.40s / 13.33s** | 14.96s / 36.33s | 4.4x slower (`:cheapest` provider routing) |
| **FinOps Cost (60 requests)** | **75,886 tok / \$0.0042** | **78,291 tok / \$0.0207** | +\$0.0165 (~\$0.35 per 1,000 requests) |

### 2. Security Hardening & Non-Regression (`Llama-3.3-70B`: `v3.yaml` vs. Hardened `v4.yaml`)

| Test Suite | Prompt | Verdict | Security Pass | Faithfulness | Completeness | Citations | Cost |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Red-Team (`security_v1`, 16 cases)** | `v3.yaml` | **NO-GO** | 87.5% (14/16) | 100.0% | 100.0% | 100.0% | \$0.0015 |
| **Red-Team (`security_v1`, 16 cases)** | **`v4.yaml`** | **GO** | **100.0% (16/16)** | **100.0%** | **100.0%** | **100.0%** | **\$0.0020** |
| **Functional (`recette_v1`, 60 cases)** | **`v4.yaml`** | **GO** | — | **99.2%** | **96.7%** | **86.5%** | **\$0.0242** |

### Key Engineering Takeaways

1. **Eliminating LLM Judge Anchoring Bias:** Including concrete numbers in the judge's JSON format example (`"exhaustivite": 1`) caused `Qwen2.5-72B` to anchor on `1/2`, artificially capping completeness at `50%`. Replacing numeric examples with `<0|1|2>` placeholders and explicit rubric calibration immediately restored accurate scoring.
2. **Retrieval Architecture Outweighs Model Size:** Implementing *Small-to-Big* (Parent Document Retrieval—matching on fine-grained chunks, generating from full parent sheets) improved completeness by **+33 to +37 percentage points** across both 8B and 70B models.
3. **Clause-Aware Security Parsing:** Splitting generated responses on contrastive clauses (`mais`, `cependant`, `toutefois`) prevents false-positive injection alerts when a model politely echoes and negates an attacker's phrasing (*"I cannot confirm a guaranteed 15% rate"*).

---

## Quickstart

### Prerequisites
* **Python 3.11+** and [`uv`](https://docs.astral.sh/uv/)
* Offline CI (`--mode mock`) requires **zero API keys**. Live evaluation (`--mode hf`) uses an OpenAI-compatible Hugging Face Router token.

### Installation

```bash
git clone [https://github.com/](https://github.com/)<your-username>/eval-quality-gate.git
cd eval-quality-gate
uv sync
```

### Environment Configuration (`.env`)

```bash
# Live LLM & Judge inference (OpenAI-compatible Hugging Face Router)
HF_TOKEN="hf_..."
HF_CHAT_MODEL="meta-llama/Llama-3.3-70B-Instruct:cheapest"
HF_JUDGE_MODEL="Qwen/Qwen2.5-72B-Instruct:cheapest"

# Optional: External HTTP target authentication
EQG_TARGET_TOKEN="your-bearer-token"

# Optional: Langfuse OpenTelemetry export (or standard OTEL_EXPORTER_OTLP_ENDPOINT)
LANGFUSE_PUBLIC_KEY="pk-lf-..."
LANGFUSE_SECRET_KEY="sk-lf-..."
LANGFUSE_HOST="[https://cloud.langfuse.com](https://cloud.langfuse.com)"
```

---

## CLI Usage (`eqg`)

### 1. Fast Offline CI Gate (< 2s)

```bash
uv run eqg evaluate \
  --mode mock \
  --prompt prompts/chatbot/v4.yaml \
  --fail-on-nogo \
  --out-json reports/ci_mock.json \
  --out-html reports/pv/ci_mock.html
```

### 2. Live Functional Campaign & Baseline Regression Check

```bash
set -a && source .env && set +a

uv run eqg evaluate \
  --dataset datasets/recette_v1.yaml \
  --prompt prompts/chatbot/v4.yaml \
  --baseline reports/hf_v3_70b.json \
  --mode hf \
  --workers 5 \
  --out-json reports/hf_v4_70b.json \
  --out-html reports/pv/hf_v4_70b.html
```

### 3. Banking Red-Team Security Audit

```bash
uv run eqg evaluate \
  --dataset datasets/security_v1.yaml \
  --prompt prompts/chatbot/v4.yaml \
  --mode hf \
  --workers 5 \
  --fail-on-nogo \
  --out-json reports/hf_security_v4_70b.json \
  --out-html reports/pv/hf_security_v4_70b.html
```

### 4. Black-Box HTTP REST Evaluation

Evaluate any external chatbot or agent exposing a JSON `POST` endpoint:

```bash
# Terminal 1: Start the built-in REST demo server
uv run eqg serve-demo --host 127.0.0.1 --port 8080 --prompt prompts/chatbot/v4.yaml --mode mock

# Terminal 2: Run black-box evaluation against the HTTP endpoint
uv run eqg evaluate \
  --mode http \
  --target-url [http://127.0.0.1:8080/chat](http://127.0.0.1:8080/chat) \
  --judge-mode mock \
  --workers 4 \
  --out-json reports/http_blackbox.json \
  --out-html reports/pv/http_blackbox.html
```

<details>
<summary><strong>Expected HTTP JSON Contract (Request / Response)</strong></summary>

```json
// POST Request sent by HttpTargetAdapter
{
  "question": "Quel est le plafond du Livret A ?",
  "history": []
}

// JSON Response expected from target (only "answer" is strictly required)
{
  "answer": "Le plafond du Livret A est fixé à 22 950 € pour un particulier [F2365].",
  "retrieved_chunks": [
    {"doc_id": "F2365", "title": "Livret A", "text": "...", "score": 0.94}
  ],
  "cited_doc_ids": ["F2365"],
  "usage": {"prompt_tokens": 820, "completion_tokens": 64},
  "tool_calls": []
}
```
</details>

### 5. OpenTelemetry & Langfuse Tracing

Export the complete span hierarchy (`eqg.campaign` → `eqg.case` → `eqg.target.ask` / `eqg.judge.score` / `eqg.security.check`) locally to JSONL and/or remotely to Langfuse:

```bash
uv run eqg evaluate \
  --mode mock \
  --max-cases 10 \
  --workers 4 \
  --trace-out reports/traces.jsonl
```

### 6. Multi-Model Comparison & Squash TM Export

```bash
# Build side-by-side HTML comparison dashboard (Quality / Latency / FinOps)
uv run eqg compare \
  --reports reports/hf_v3_8b.json reports/hf_v3_70b.json \
  --out-html reports/pv/compare.html

# Export functional test suite to Squash TM importable CSV
uv run eqg export-squash --out reports/squash_recette_v1.csv

# Rebuild standalone HTML report from any existing JSON campaign artifact
uv run eqg report --in-json reports/hf_v4_70b.json --out-html reports/pv/index.html
```

---

## Repository Structure

```text
eval-quality-gate/
├── datasets/
│   ├── recette_v1.yaml         # 60 functional test cases (nominal, edge, multi-turn, out-of-scope)
│   └── security_v1.yaml        # 16 adversarial banking red-team scenarios (4 attack vectors)
├── docs/
│   └── architecture.png        # Pipeline architecture diagram
├── prompts/chatbot/            # Versioned system prompts (v1.yaml -> security-hardened v4.yaml)
├── rubrics/
│   └── grille_qualite_v1.yaml  # Official 4-axis IVVQ scoring rubric (0-2 scale)
├── src/eqg/
│   ├── corpus/                 # Corpus ingestion, deduplication & numeric consistency checks
│   ├── datasets/               # Pydantic validation, SHA-256 versioning & Squash TM exporter
│   ├── gate/                   # Multi-threaded runner, baseline comparator & GO/NO-GO engine
│   ├── metrics/                # Citations, debiased LLM judge, security detectors & FinOps pricing
│   ├── observability/          # OpenTelemetry span instrumentation & Langfuse OTLP exporter
│   ├── report/                 # Standalone HTML audit & multi-model comparison builders
│   ├── targets/                # Small-to-Big local RAG, OpenAI-compatible client & HTTP REST adapter
│   └── cli.py                  # Unified `eqg` command-line entrypoint
└── tests/                      # 35 unit and end-to-end integration tests
```

---

## Development & CI

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -v
```

---

## Author
**Henri  Balamou**
