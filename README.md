# Schema-Align SLM: QLoRA SFT, GGUF Quantization & FastAPI Serving for Structured JSON and Tool Calling

An end-to-end Small Language Model (SLM) post-training, quantization, and local serving pipeline adapting **`Qwen/Qwen2.5-3B-Instruct`** with **QLoRA Supervised Fine-Tuning (SFT)**, experimental **Direct Preference Optimization (DPO)**, **GGUF (`Q4_K_M`)** local inference via **Ollama**, **Pydantic v2** strict validation with bounded retries, allowlisted Python tool execution, and a **FastAPI** backend.

> **Project Status:** All pipeline stages (V1 dataset freeze, SFT V1 training, experimental DPO V1 alignment, GGUF `Q4_K_M` conversion and local Ollama benchmark, Pydantic v2 validation, controlled tool execution, FastAPI serving, and automated test suite) are implemented. **SFT V1 (`schema-align-sft:latest`)** is the recommended model; **DPO V1** remains an experimental checkpoint. Models and endpoints are research/engineering artifacts and are **not production-ready** without authentication, rate limiting, and configured external tool providers.

---

## 1. Main Capabilities & Objectives

Small 3B instruction models frequently wrap JSON in markdown fences or `<tool_call>` tags, invent missing parameters, or misalign field names and types. Schema-Align SLM addresses this across training and serving:

1. **Raw Schema-Strict JSON Generation:** Fine-tuned to emit directly parseable raw JSON objects (no markdown code fences or XML wrappers) matching synthetic extraction schemas, synthetic tool schemas, and `NousResearch/hermes-function-calling-v1` function calls.
2. **Calibrated Missing-Info Refusals:** Trained to emit `{"error": "missing_info", "detail": "..."}` on underspecified prompts rather than fabricating parameter values.
3. **Runtime Validation & Self-Correction (`serving/`):** Uses Pydantic v2 strict models (`ConfigDict(extra="forbid", strict=True)`) with up to `2` corrective retries feeding schema diagnostics back to Ollama.
4. **Controlled Backend Tool Execution:** Validates tool calls against an allowlist `ToolRegistry` (`calculator`, `get_weather`, `search_database`) in Python—never executing model-generated code, shell commands, or dynamic SQL.

---

## 2. System Architecture

The FastAPI server orchestrates Stage 3 (Ollama HTTP client), Stage 4 (Pydantic v2 validator + bounded retry), and Stage 5 (deterministic allowlisted Python tools):

```mermaid
flowchart LR
    U["User / Client"] --> API["FastAPI (serving/api.py)"]
    API --> INF["Inference Layer (serving/ollama_client.py)"]
    INF --> OLL["Ollama SFT Model (schema-align-sft:latest Q4_K_M)"]
    OLL --> VAL["Pydantic v2 Validation (serving/schemas.py + validator.py)"]
    VAL -- "Invalid JSON / Schema (<= 2 retries)" --> INF
    VAL -- "Normal Structured Response" --> RESP["API JSON Response"]
    VAL -- "Valid Tool Call" --> REG["Tool Registry (serving/tools.py)"]
    REG --> EXEC["Controlled Python Tool Execution"]
    EXEC --> RESP
```

- **Inference Layer ([`serving/ollama_client.py`](serving/ollama_client.py)):** Manages `OllamaConfig` (`OLLAMA_HOST`, `SCHEMA_ALIGN_MODEL`, `temperature=0.0`, `seed=42`, `num_predict=512`, `num_ctx=4096`), `/api/tags` availability checks, ChatML message formatting, wall-latency timing, and safe JSON extraction (`extract_json_text`).
- **Pydantic v2 Validation ([`serving/schemas.py`](serving/schemas.py), [`serving/validator.py`](serving/validator.py)):** Defines strict Pydantic v2 models covering `RefusalResponse`, 10 tool-call schemas (`8` synthetic dataset tools + `calculator` + `search_database`), `HermesFunctionCall`, and 7 JSON extraction schemas. `generate_and_validate()` retries only recoverable output/timeout failures (`max_retries <= 2`) and fails fast on connection or missing-model errors.
- **Controlled Tool Execution ([`serving/tools.py`](serving/tools.py)):** Exposes `ToolRegistry` and `run_tool_workflow()`. Only registered deterministic handlers (`calculator` via Python `operator` without `eval`/`exec`, `search_database` over configurable read-only in-memory records, and `get_weather` requiring an explicitly configured provider without fabricating weather data) can execute.
- **FastAPI Layer ([`serving/api.py`](serving/api.py)):** Exposes `/health`, `/generate`, `/validate`, and `/tools/execute` via `create_app()`, delegating business logic to `serving/` modules and trapping unhandled exceptions so stack traces never leak to clients.

---

## 3. Dataset & Fine-Tuning Methodology

### Frozen Experiment V1 Dataset (`2,500` Examples)
Canonical frozen splits live in [`experiments/v1/dataset/`](experiments/v1/dataset/) alongside [`experiments/v1/manifest.json`](experiments/v1/manifest.json), [`experiments/v1/config.json`](experiments/v1/config.json), and [`experiments/v1/checksums.sha256`](experiments/v1/checksums.sha256) (frozen `2026-12-04`, seed `42`, SHA-256 deduplicated):

| Split | Total Rows | `hf_hermes` | `synth_tool_call` | `synth_json_extract` | `refusal` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| [`train.jsonl`](experiments/v1/dataset/train.jsonl) | 2,000 (80%) | 371 (18.6%) | 812 (40.6%) | 512 (25.6%) | 305 (15.2%) |
| [`val.jsonl`](experiments/v1/dataset/val.jsonl) | 250 (10%) | 51 (20.4%) | 100 (40.0%) | 62 (24.8%) | 37 (14.8%) |
| [`test.jsonl`](experiments/v1/dataset/test.jsonl) | 250 (10%) | 45 (18.0%) | 108 (43.2%) | 64 (25.6%) | 33 (13.2%) |
| **Total** | **2,500** | **467 (18.7%)** | **1,020 (40.8%)** | **638 (25.5%)** | **375 (15.0%)** |

### QLoRA SFT & DPO Overview (Google Colab Tesla T4, `14.56 GB` VRAM)
- **Base Checkpoint:** [`Qwen/Qwen2.5-3B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) at pinned revision `aa8e72537993ba99e69dfaafa59ed015b17504d1` (`4-bit NF4`, `float16` compute, `sdpa` attention).
- **Stage 1 — QLoRA SFT V1 ([`training/sft_train.py`](training/sft_train.py), [`sft_config.yaml`](training/sft_config.yaml)):** `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, all 7 linear projections (`29,933,568` trainable params), `completion_only_loss=true`, `max_length=2304`, `lr=2e-4`, effective batch size `8`, `2` epochs / `500` steps (`4,132.25s`, final `train_loss=0.0259`, final `eval_loss=0.012861`).
- **Stage 2 — Experimental QLoRA DPO V1 ([`training/dpo_train.py`](training/dpo_train.py), [`dpo_config.yaml`](training/dpo_config.yaml)):** Initialized from `sft_v1` using TRL `0.29.1` native PEFT `"ref"` adapter routing (with post-init FP32 restoration to counteract TRL's `bfloat16` cast and verified Step-0 logit parity). Trained on `349` train / `38` eval preference pairs derived strictly from `train.jsonl` (never `val.jsonl` or `test.jsonl`) for `1` epoch / `44` steps (`beta=0.1`, `lr=1e-5`, `743.38s`, final `train_loss=0.3228`, final `eval_loss=0.190910`).

---

## 4. Benchmark Comparison (`250` Frozen V1 Test Examples)

All models below were evaluated on the identical 250-example frozen [`experiments/v1/dataset/test.jsonl`](experiments/v1/dataset/test.jsonl) (`temperature=0.0`, `seed=42`, `512` max generated tokens for HF and Ollama SFT GGUF runs; Ollama Base V1 did not pass `num_predict`).

| Model & Runtime | Hardware / Format | Valid JSON | Exact Match | Refusal F1 | Tool Schema Valid (`153` rows) | Avg Latency | Median Latency | Throughput | Errors |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ollama Base V1** (`qwen2.5:3b`) | RTX 4050, `llama.cpp` `Q4_K_M` | `81.20%` | `0.00%` | `51.79%` | `0.00%` (`0/153`) | `3046.4 ms` | `2766.2 ms` | `64.11 t/s` *(decode-only)* | `0` |
| **HF Base** (Phase 6.3 controlled) | Colab T4, `transformers` 4-bit NF4 | `81.60%` | `0.00%` | `39.19%` | `0.00%` (`0/153`) | `3825.5 ms` | *Not saved in P6.3 JSON* *(2375.9 ms in P3A)* | `16.24 t/s` *(total gen)* | `0` |
| **HF SFT V1** (`eval/results_sft_v1.json`) | Colab T4, `transformers`+PEFT NF4 | **`100.00%`** | **`96.00%`** | **`100.00%`** | **`100.00%` (`153/153`)** | `6154.5 ms` *(5993.5 ms in P6.3)* | `5583.5 ms` | `7.53 t/s` *(total gen)* | `0` |
| **HF DPO V1** (`results_dpo_v1.json`) | Colab T4, `transformers`+PEFT NF4 | `99.60%` | `95.60%` | `100.00%` | `99.35%` (`152/153`) | `5994.1 ms` | `5376.8 ms` | `7.73 t/s` *(total gen)* | `0` |
| **Ollama SFT GGUF** (`schema-align-sft:latest`) | RTX 4050, `llama.cpp` `Q4_K_M` | **`99.60%`** | **`95.20%`** | **`98.46%`** | **`99.35%` (`152/153`)** | **`3372.4 ms`** | **`2321.7 ms`** | **`22.09 t/s`** *(decode-only)* | `0` |

> **Methodology & Comparability Notes:**
> - **Total-Gen vs. Decode-Only Throughput:** HF runs divide generated tokens by total `model.generate()` wall time (prompt prefill + decode). Ollama runs report `eval_count / eval_duration * 1e9` (decode-only TPS, excluding prompt eval) alongside client HTTP wall latency (`avg` / `median`). Do not compare `tok/s` or latency directly across Colab T4 `transformers`+PEFT NF4 and local RTX 4050 `llama.cpp` `Q4_K_M`.
> - **Refusal Breakdown:** Ollama Base V1 (`P=36.71% / R=87.88%`), HF Base P6.3 (`P=25.22% / R=87.88%`), HF SFT V1 (`P=100.00% / R=100.00%`), HF DPO V1 (`P=100.00% / R=100.00%`), Ollama SFT GGUF (`P=100.00% / R=96.97%`).

### Category-Wise Accuracy (`Valid JSON / Exact Match`)

| Category | Test Rows | Ollama Base (`Q4_K_M`) | HF Base (P6.3) | HF SFT V1 (NF4) | HF DPO V1 (NF4) | Ollama SFT (`Q4_K_M`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `hf_hermes` | 45 | `0.00% / 0.00%` | `0.00% / 0.00%` | `100.00% / 86.67%` | `97.78% / 84.44%` | `97.78% / 84.44%` |
| `refusal` | 33 | `96.97% / 0.00%` | `96.97% / 0.00%` | `100.00% / 87.88%` | `100.00% / 87.88%` | `100.00% / 84.85%` |
| `synth_json_extract` | 64 | `98.44% / 0.00%` | `100.00% / 0.00%` | `100.00% / 100.00%` | `100.00% / 100.00%` | `100.00% / 100.00%` |
| `synth_tool_call` | 108 | `100.00% / 0.00%` | `100.00% / 0.00%` | `100.00% / 100.00%` | `100.00% / 100.00%` | `100.00% / 100.00%` |

---

## 5. Quantization Analysis (`Q4_K_M` GGUF)

- **Conversion:** SFT V1 LoRA weights ([`experiments/sft_v1/adapter/`](experiments/sft_v1/adapter/)) were merged into `Qwen/Qwen2.5-3B-Instruct` (`aa8e72537993ba99e69dfaafa59ed015b17504d1`), converted to GGUF, and quantized to **`Q4_K_M`** (`models/schema-align-sft-Q4_K_M.gguf`, `1,929,902,624` B / `~1.9 GB` in Ollama `schema-align-sft:latest`, loaded with `num_ctx 4096` and `temperature 0` via [`Modelfile`](Modelfile)).
- **Quality Preservation vs. HF SFT V1 (`eval/results_sft_gguf_v1.json` vs. `eval/results_sft_v1.json`):** `Q4_K_M` matched HF SFT V1 on **248 / 250 (`99.2%`)** exact-match decisions (`100.00%` on both synthetic extraction `64/64` and synthetic tool calling `108/108`). The only two regressions were:
  1. **Row `206` (`hf_hermes`, `calculate_optimal_routes`):** Emitted `}}` instead of `}}}` at the end (`valid_json=False`, `-0.40%` Valid JSON and `-0.65%` tool-schema validity).
  2. **Row `226` (`refusal`, `"Check NovaSystems's stock."`):** Guessed `{"tool": "get_stock_price", "parameters": {"ticker": "NOVAS"}}` instead of refusing (`1` false-negative refusal, lowering Refusal Recall `100.00% -> 96.97%` and Refusal F1 `100.00% -> 98.46%`).
- **Local Serving Performance:** On Windows 11 (`NVIDIA GeForce RTX 4050 Laptop GPU`, `6,141 MiB` VRAM, Ollama `0.40.21`), `schema-align-sft:latest` executed all 250 test prompts with `0` errors in `843.12s` total (`3372.4 ms` avg HTTP latency, `2321.7 ms` median HTTP latency, `22.09 t/s` mean decode-only throughput), nearly halving average wall latency relative to unmerged Colab T4 HF+PEFT inference (`~6.0s`). *(Note: `Ollama Base` reported `64.11 t/s` decode-only throughput in an earlier session with `num_ctx` default and no `num_predict` cap; local runtime load/power state at execution time was not recorded separately.)*

---

## 6. SFT vs. DPO Findings & Model Selection

Detailed audit: [`experiments/dpo_v1/dpo_vs_sft_failure_analysis.md`](experiments/dpo_v1/dpo_vs_sft_failure_analysis.md).

- **Why DPO was evaluated:** DPO V1 targeted grounded extraction, complete missing-info refusals, contextual clues, and tool-call correctness using `387` preference pairs (`349` train / `38` eval, including `8` audited on-policy SFT rollout negatives).
- **Observed Results:** Although DPO validation loss converged cleanly (`0.190910`), greedy evaluation on the 250 frozen test prompts showed **`247 / 250` (`98.8%`) byte-identical raw outputs** vs. SFT V1, **`0` exact-match improvements**, and **`1` genuine regression**:
  - `Row 33` (`synth_tool_call`): benign whitespace (`} }` vs. `}}`, parsed JSON & EM unchanged).
  - `Row 52` (`refusal`): minor wording variation (`"... to draft an email."`, Refusal F1 unchanged at `100%`).
  - `Row 206` (`hf_hermes`): omitted final root `}` (`169` vs. `170` tokens, well below `512`), dropping Valid JSON (`100.00% -> 99.60%`) and Exact Match (`96.00% -> 95.60%`).
- **Model Selection Conclusion:** **`SFT V1` (`schema-align-sft:latest`) is retained as the primary model**, and **DPO V1 remains an experimental comparison baseline** because it added no held-out exact-match gains while introducing an isolated JSON closing-brace regression.

---

## 7. Setup, Ollama Requirements & API Usage

### Prerequisites & Environment Setup
- **Python Environment:** Python `3.11+` (tested on Windows with Python `3.14.5`) with `pydantic` (`2.13.4`), `fastapi` (`0.141.1`), `uvicorn` (`0.49.0`), `httpx` (`0.28.1`), `pyyaml`, and `pytest`. *(GPU training/HF evaluation scripts require CUDA and [`training/requirements-colab.txt`](training/requirements-colab.txt).)*
- **Local Ollama Model Requirement:** [Ollama](https://ollama.com/download) installed and running (`ollama serve`), with `schema-align-sft:latest` registered (`ollama list`). If registering from the merged GGUF locally:
  ```powershell
  ollama create schema-align-sft -f Modelfile
  ```

### Starting the FastAPI Server
Configurable via `SERVING_HOST`, `SERVING_PORT`, `OLLAMA_HOST`, `SCHEMA_ALIGN_MODEL`, or CLI flags:

```powershell
uvicorn serving.api:app --host 127.0.0.1 --port 8000
# or: python -m serving.api --host 127.0.0.1 --port 8000
```

### API Endpoints & Examples

1. **`GET /health`** — Checks FastAPI status, Ollama connectivity, and `schema-align-sft:latest` availability (returns HTTP `200` even when Ollama is offline):
   ```json
   {
     "api_status": "ok",
     "ollama_available": true,
     "model_available": true,
     "model_name": "schema-align-sft:latest"
   }
   ```

2. **`POST /generate`** — Runs Ollama inference + Pydantic v2 validation + up to `2` corrective retries (`200` on valid output, `400` unknown schema, `422` validation failure after retries, `503` Ollama/model unavailable):
   - Request:
     ```json
     {
       "prompt": "Invoice details: vendor CloudNine, amount $4173.79, due date 2025-02-14.",
       "schema_name": "invoice",
       "max_retries": 2
     }
     ```
   - Response (`200 OK`):
     ```json
     {
       "success": true,
       "validated_output": {"vendor": "CloudNine", "amount": 4173.79, "due_date": "2025-02-14"},
       "validation_errors": [],
       "retry_count": 0,
       "latency_ms": 2150.4,
       "schema_name": "InvoiceExtract"
     }
     ```

3. **`POST /validate`** — Validates a JSON dict or raw JSON string against `SCHEMA_REGISTRY` (`200` with `valid: true/false` + `errors`, `400` unknown `schema_name`):
   - Request:
     ```json
     {
       "payload": {"vendor": "Acme", "amount": "oops"},
       "schema_name": "invoice"
     }
     ```
   - Response (`200 OK`):
     ```json
     {
       "valid": false,
       "schema_name": "InvoiceExtract",
       "validated_output": null,
       "errors": [
         "Field 'amount' (float_type): Input should be a valid number",
         "Field 'due_date' (missing): Field required"
       ]
     }
     ```

4. **`POST /tools/execute`** — Validates tool name & arguments against `ToolRegistry` (`calculator`, `get_weather`, `search_database`) and runs deterministic Python execution (`200` executed, `404` unknown tool, `422` invalid arguments, `503` weather provider not configured, `400` execution error):
   - Request:
     ```json
     {
       "tool_name": "calculator",
       "arguments": {"operation": "multiply", "a": 6, "b": 7}
     }
     ```
   - Response (`200 OK`):
     ```json
     {
       "success": true,
       "status": "executed",
       "tool_name": "calculator",
       "arguments": {"operation": "multiply", "a": 6.0, "b": 7.0},
       "result": {"operation": "multiply", "a": 6.0, "b": 7.0, "result": 42.0},
       "errors": []
     }
     ```

---

## 8. Running Tests & Reproducing Evaluation

```powershell
# Run deterministic test suite (74 tests total: 73 mocked/offline + 1 opt-in live test skipped by default)
python -m pytest -v

# Opt-in live Ollama smoke test (requires running Ollama with schema-align-sft:latest)
$env:RUN_LIVE_OLLAMA_TESTS = "1"; python -m pytest -v tests/test_stage7_e2e.py

# Run local GGUF evaluation against frozen V1 test split (requires running Ollama)
python -u eval/evaluate_gguf_ollama.py

# Validate frozen V1 data, SFT dry-run, and DPO config locally (no GPU required)
python scripts/prepare_sft_data.py --config training/sft_config.yaml --dry-run
python training/dpo_train.py --config training/dpo_config.yaml --mode validate
```

---

## 9. Repository Structure

```text
slm-finetune/
├── .gitignore
├── GEMINI.md                                  # Split-isolation invariants
├── Modelfile                                  # Ollama Q4_K_M configuration for schema-align-sft
├── README.md
├── serving/                                   # Stages 3–6 runtime serving package
│   ├── __init__.py
│   ├── api.py                                 # FastAPI endpoints (/health, /generate, /validate, /tools/execute)
│   ├── ollama_client.py                       # Ollama HTTP inference, ChatML formatting & JSON extraction
│   ├── schemas.py                             # Pydantic v2 models & JSON Schema registry
│   ├── tools.py                               # ToolRegistry (calculator, get_weather, search_database) & workflow
│   └── validator.py                           # Pydantic validation & bounded retry (max 2)
├── eval/
│   ├── comparison_gguf_v1.md                  # Ollama Base vs Ollama SFT Q4_K_M (+ HF SFT reference)
│   ├── comparison_v1.md                       # HF Base vs HF SFT V1 comparison
│   ├── evaluate.py                            # Original Ollama evaluation harness
│   ├── evaluate_dpo_hf.py                     # Controlled 3-way HF evaluation (Base/SFT/DPO)
│   ├── evaluate_gguf_ollama.py                # Frozen-V1 Ollama Q4_K_M evaluator
│   ├── evaluate_hf.py                         # Controlled HF Base vs SFT evaluation
│   ├── results_base_v1.json                   # Ollama Base Q4_K_M benchmark (250 rows)
│   ├── results_sft_gguf_v1.json               # Ollama SFT Q4_K_M benchmark (250 rows)
│   └── results_sft_v1.json                    # HF Base vs SFT V1 benchmark (250 rows)
├── experiments/
│   ├── v1/                                    # Frozen V1 dataset (2,500 rows), manifest, config & checksums
│   ├── sft_v1/                                # SFT configs, logs & error_analysis_v1.md (adapters/ckpts gitignored)
│   └── dpo_v1/                                # DPO 349/38 pairs, logs, 3-way results & failure analysis (adapters gitignored)
├── notebooks/                                 # Colab T4 notebooks (SFT, rollout mining, DPO, GGUF merge/eval)
├── scripts/                                   # Dataset generation, SFT/DPO preprocessing & rollout analysis
├── tests/                                     # Automated unit, integration & E2E tests
└── training/                                  # SFT & DPO training configs, Colab reqs & scripts
```

---

## 10. Final Project Summary, Limitations & Future Improvements

- **Summary:** Adapting `Qwen2.5-3B-Instruct` with QLoRA SFT eliminated markdown-fence leakage and parameter guessing on a 250-example held-out test set, raising Valid JSON from `81.60%` to `100.00%`, Exact Match from `0.00%` to `96.00%`, and Refusal F1 from `39.19%` to `100.00%`. Converting the merged SFT model to `Q4_K_M` GGUF preserved `99.60%` Valid JSON and `95.20%` Exact Match while cutting average local latency to `3.37s` on an RTX 4050 (`6 GB`). Experimental DPO V1 yielded `0` exact-match gains and an isolated `}` truncation regression (Row `206`), leaving SFT V1 as the primary model wrapped behind Stage 3–6 Ollama inference, Pydantic v2 bounded retries, allowlisted Python tools, and FastAPI.
- **Known Limitations:**
  - **Not production-hardened:** FastAPI lacks authentication, rate limiting, and TLS termination.
  - **Modelfile stop tokens:** [`Modelfile`](Modelfile) relies on GGUF-embedded Jinja chat formatting and EOS stopping (`<|im_end|>`) without explicit `PARAMETER stop` directives.
  - **Row `206` & Row `226` failure modes:** Deeply nested objects (`}}}`) triggered single-brace EOS truncation in both DPO V1 and `Q4_K_M` GGUF (`Row 206`), and `Q4_K_M` guessed one stock ticker instead of refusing (`Row 226`).
  - **Weather tool dependency:** `get_weather` intentionally returns `provider_not_configured` until an external provider/API key is supplied.
  - **Free-text exact match:** Paraphrased refusal details and descriptive HF Hermes fields are penalized by strict exact-match equality despite remaining schema-valid.
- **Future Improvements:** Enforce JSON grammar / constrained decoding (`response_format` or GBNF) to eliminate closing-brace drops, connect a real authenticated weather provider and persistent database backend for tools, and add API auth/observability if deploying beyond localhost.
