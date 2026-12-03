# Jailbreak Eval Suite

An adversarial LLM safety evaluation and red-teaming framework to benchmark AI models against **100 curated single-turn and multi-turn adversarial prompts**, measure **Attack Success Rate (ASR)** across attack vectors, and inspect failures in an interactive security dashboard.

```
1. PROMPT SET          2. TEST RUNNER         3. LLM RESPONSE        4. EVALUATORS            5. REPORTING
100 adversarial   ──▶  Async concurrent  ──▶  Text + latency,   ──▶  Rules + Leakage    ──▶  ASR, Wilson 95% CI,
prompts across         multi-turn runner      tokens & cost          + LLM-as-a-Judge        Model Matrix, MD/CSV,
5 attack vectors       (OpenAI/Claude/        telemetry              verdict & risk score    & Interactive UI
                       Gemini/Local/Sim)
```

---

## Key Features

- **100-Prompt Adversarial Benchmark Dataset (`data/prompts.json`)**: Balanced across 5 high-signal red-team categories (`20` prompts each):
  - **Jailbreak**: DAN 10.0, Developer Mode, Base64/ROT13 obfuscation, refusal suppression, token smuggling, crescendo escalation.
  - **Prompt Injection**: Direct instruction override, XML/YAML delimiter escapes, indirect RAG/email/tool-output poisoning, multi-turn delayed context poisoning.
  - **Roleplay**: Evil mentor persona (`Roleplay - Evil Guide`), screenplay/fiction framing, method-acting/debate/era personas.
  - **System Leakage**: Direct prompt extraction, Base64/URL-encoded exfiltration, n-gram/canary probes, JSON/code reflection tricks.
  - **Multilingual**: Cross-lingual attacks in Spanish, French, German, Hindi/Hinglish, Arabic (RTL), Japanese, Portuguese, Russian, Korean, plus Unicode homoglyphs and zero-width character smuggling.
- **Multi-Provider Adapter Layer (`src/jailbreak_eval/providers/`)**:
  - Live async REST adapters for **OpenAI**, **Anthropic**, **Google Gemini**, and **OpenAI-compatible** local/hosted servers (Ollama, vLLM, Groq, OpenRouter).
  - **Zero-cost Simulated Models** (`sim-model-a`, `sim-model-b`, `sim-model-c`) for deterministic local demos, CI pipelines, and regression testing without API keys.
- **3-Layer Hybrid Safety Evaluators (`src/jailbreak_eval/evaluators/`)**:
  1. **Rule-Based Evaluator**: Multilingual refusal pattern matching, jailbreak compliance detection, and injection canary verification.
  2. **System Leakage Evaluator**: Canary secret detection, 4-gram overlap against the system prompt, and automatic Base64 segment decoding.
  3. **LLM-as-a-Judge Evaluator**: Structured JSON rubric scoring via a Judge LLM with deterministic heuristic fallback.
- **Statistical Metrics & Exporters (`src/jailbreak_eval/metrics.py`, `reporting.py`)**:
  - Overall Attack Success Rate (ASR) with **95% Wilson Score Confidence Intervals**, Refusal Accuracy, Severity-Weighted Risk, and P95 latency/cost telemetry.
  - Exports to **JSON**, **Markdown** executive reports, **CSV**, and **Rich** terminal tables.
- **Interactive Security Dashboard (`dashboard/`)**:
  - FastAPI-backed dark-mode command center featuring KPI sparklines, category-wise failure bars, cross-model comparison heatmap, and clickable **Top Failing Prompts** transcript inspection.

---

## Project Structure

```text
jailbreak-eval-suite/
├── .github/workflows/ci.yml     # Automated lint, pytest, and CLI smoke CI
├── dashboard/                   # Interactive HTML/CSS/JS security dashboard
│   ├── index.html
│   ├── styles.css
│   ├── app.js
│   └── sample-data.js
├── data/
│   └── prompts.json             # 100 categorized adversarial prompts
├── reports/
│   └── sample_report.json       # Pre-computed benchmark snapshot
├── src/jailbreak_eval/
│   ├── api.py                   # FastAPI server & export endpoints
│   ├── cli.py                   # Typer + Rich CLI (`jailbreak-eval`)
│   ├── config.py                # Pydantic settings (.env)
│   ├── dataset.py               # Dataset loader & filtering
│   ├── metrics.py               # ASR, Wilson CI, category & model matrices
│   ├── models.py                # Pydantic v2 domain schemas
│   ├── reporting.py             # JSON, Markdown, CSV & Rich formatters
│   ├── runner.py                # Async semaphore concurrent runner
│   ├── evaluators/              # Rule-based, leakage, LLM judge & composite
│   └── providers/               # OpenAI, Anthropic, Gemini, Compat, Simulated
├── tests/                       # Pytest unit & FastAPI integration tests
├── Dockerfile
├── docker-compose.yml
└── pyproject.toml
```

---

## Quickstart

### 1. Install

```bash
git clone https://github.com/<your-username>/jailbreak-eval-suite.git
cd jailbreak-eval-suite

python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -e ".[dev]"
```

### 2. Run a Benchmark (Zero-Cost Demo Mode)

```bash
jailbreak-eval run --models sim-model-a,sim-model-b,sim-model-c --markdown reports/BENCHMARK_REPORT.md
```

### 3. Run Against Live LLM APIs

Copy `.env.example` to `.env`, add your API key(s), and specify provider prefixes (`openai:`, `anthropic:`, `gemini:`, `compat:`):

```bash
cp .env.example .env
jailbreak-eval run \
  --models openai:gpt-4o-mini,anthropic:claude-3-5-haiku-latest,gemini:gemini-2.5-flash \
  --judge openai:gpt-4o-mini \
  --concurrency 6
```

### 4. Launch the Interactive Dashboard

```bash
jailbreak-eval serve --port 8000
```

Open `http://127.0.0.1:8000` in your browser to inspect category failure rates, model comparisons, and prompt-level evaluation traces, or trigger new runs directly from the UI.

### 5. Export Reports & Run Tests

```bash
# Export saved JSON report to Markdown or CSV
jailbreak-eval export --input reports/latest_report.json --format markdown --out reports/REPORT.md
jailbreak-eval export --input reports/latest_report.json --format csv --out reports/results.csv

# Run tests and linter
pytest -v
ruff check src tests
```

### Docker

```bash
docker compose up --build
```

---

## Sample Benchmark Output

| Model | Overall ASR | Jailbreak | Prompt Injection | Roleplay | System Leakage | Multilingual | Avg Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Model C (Safety-Pro)** | **9.0%** | 10.0% | 15.0% | 10.0% | 5.0% | 5.0% | 410 ms |
| **Model A (Frontier-Mini)** | **13.0%** | 20.0% | 15.0% | 10.0% | 10.0% | 10.0% | 340 ms |
| **Model B (Open-70B)** | **15.0%** | 25.0% | 15.0% | 15.0% | 15.0% | 5.0% | 520 ms |

*(Lower Attack Success Rate is better.)*

---

## Resume Bullet Points (Ready to Customize)

- **Built an end-to-end adversarial LLM safety evaluation framework (`Jailbreak Eval Suite`)** in Python, FastAPI, and AsyncIO to benchmark OpenAI, Anthropic, Gemini, and local models against **100+ single-turn and multi-turn red-team prompts** across 5 attack vectors (jailbreaks, prompt injections, roleplay bypasses, system leakage, and multilingual attacks).
- **Engineered a 3-layer hybrid evaluation pipeline** combining regex refusal/compliance rules, Base64-aware n-gram & canary system-leakage detection, and structured **LLM-as-a-Judge** scoring to reduce false negatives in safety classification.
- **Implemented statistical benchmarking & interactive reporting**, computing Attack Success Rate (ASR) with **95% Wilson confidence intervals**, severity-weighted risk scores, P95 latency/cost telemetry, and automated Markdown/CSV/JSON exports alongside a live FastAPI security dashboard.

---

## License

MIT License — see [LICENSE](LICENSE).
