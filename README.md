# Schema-Align SLM: QLoRA SFT + DPO Fine-Tuning for Structured JSON & Tool Calling

A local-first Small Language Model (SLM) post-training and inference benchmarking pipeline. This project adapts **Qwen2.5-3B** using **QLoRA Supervised Fine-Tuning (SFT)** and **Direct Preference Optimization (DPO)** to enforce strict JSON schema adherence, accurate function calling, and reliable missing-information refusals—quantized to GGUF (`Q4_K_M`) and served locally via **Ollama** and **FastAPI** on an NVIDIA RTX 4050 (6 GB VRAM).

---

## 🎯 Project Objectives
1. **Eliminate Schema Hallucinations:** Train a compact 3B model to output raw, valid JSON matching target function-calling and entity-extraction schemas without markdown fences or conversational filler.
2. **Calibrate Missing-Info Refusals:** Prevent the model from inventing parameter values when required context is absent by training on explicit refusal examples (`{"error": "missing_info", "detail": "..."}`).
3. **Quantify Post-Training Gains:** Benchmark the exact same 250-row hold-out test split across four stages: **Untrained Base** $\rightarrow$ **QLoRA SFT** $\rightarrow$ **SFT + DPO** $\rightarrow$ **FastAPI Pydantic Retry Guard**.
4. **Optimize for Consumer Edge Hardware:** Package weights into 4-bit GGUF format for sub-second steady-state local inference on 6 GB VRAM.

---

## 🏗️ Repository Architecture

```text
slm-finetune/
├── data/
│   ├── raw/                  # Cached Hugging Face dataset downloads (gitignored)
│   └── processed/
│       ├── train.jsonl       # 2,000 rows (80%) — 15.2% refusal examples (305)
│       ├── val.jsonl         #   250 rows (10%) — 14.8% refusal examples (37)
│       └── test.jsonl        #   250 rows (10%) — 13.2% refusal examples (33) (locked V1 benchmark)
├── experiments/
│   └── v1/                   # Frozen Experiment V1 (2026-12-04)
│       ├── manifest.json     # V1 metadata, lineage, and validation status
│       ├── config.json       # Generation & evaluation parameters (seed=42, temp=0.0)
│       ├── checksums.sha256  # Verified SHA-256 checksums for V1 artifacts & scripts
│       ├── dataset/          # Frozen copies of train/val/test JSONL splits
│       └── baseline/         # Frozen results_base_v1.json
├── scripts/
│   └── prepare_data.py       # HF Hermes parser, synthetic generator, SHA-256 deduplicator & validator
├── tests/
│   └── test_prepare_data.py  # Pytest regression suite (5/5 passing)
├── eval/
│   ├── evaluate.py           # Local Ollama evaluation harness (JSON validity, Exact Match, Refusal P/R/F1, latency)
│   └── results_base_v1.json  # Frozen Experiment V1 baseline logs (untrained qwen2.5:3b)
├── training/                 # QLoRA SFT & DPO training scripts (in progress)
├── notebooks/                # Google Colab T4 training & GGUF export notebooks (in progress)
├── serving/                  # FastAPI + Pydantic validation & retry service (planned)
└── GEMINI.md                 # Project invariants & split-isolation rules
```

---

## 📊 Current Progress & Roadmap

- [x] **Phase 0 — Project Setup & Context Guardrails:** Configured repository structure, `.gitignore`, and `GEMINI.md` rules enforcing strict train/val/test isolation.
- [x] **Phase 1 — Dataset Curation, Bug Fixes & Experiment V1 Freeze (`scripts/prepare_data.py`):**
  - Parsed `NousResearch/hermes-function-calling-v1` (kept 1,090 single-turn valid JSON rows from 1,893; 467 included after random sampling into the 2,125 non-refusal pool).
  - Fixed `send_email` prompt/JSON mismatch, enforced `seat_class="business"` for business-class flight requests, enforced `end_time = start_time + 1h` for calendar events, and added SHA-256 content-fingerprint duplicate detection across splits.
  - Verified **2,500** unique rows (**2,000** train / **250** val / **250** test), **0 schema validation errors**, **0 cross-split duplicates**, and **5/5** regression tests passing (`python -m pytest -v`).
  - Frozen as **Experiment V1** on **2026-12-04** — see [experiments/v1/manifest.json](experiments/v1/manifest.json) and [experiments/v1/checksums.sha256](experiments/v1/checksums.sha256).
- [x] **Phase 2 — Untrained Baseline Evaluation (`eval/evaluate.py`):**
  - Audited base model identity: Ollama `qwen2.5:3b` (`Q4_K_M`, ID `357c53fb659c`, `qwen2` 3.1B `Instruct` lineage) vs intended training checkpoint `Qwen/Qwen2.5-3B-Instruct` (quantization caveat noted below).
  - Benchmarked untrained `qwen2.5:3b` (`temperature=0.0`, `seed=42`) locally on all 250 locked V1 test prompts via Ollama (`eval/results_base_v1.json`).
- [ ] **Phase 3 — QLoRA SFT & DPO Training (Next — Not Started):**
  - Fine-tune `Qwen/Qwen2.5-3B-Instruct` via QLoRA (`r=16`, `lora_alpha=32`) on Google Colab T4, generate SFT rollout preference pairs from `train.jsonl` only, and align with DPO (`TRL`).
- [ ] **Phase 4 — GGUF Quantization & Post-Training Benchmark:**
  - Export merged weights to `Q4_K_M` / `Q5_K_M` GGUF, register in Ollama, and re-run `eval/evaluate.py` to measure exact gains.
- [ ] **Phase 5 — Production FastAPI Wrapper:**
  - Build an async FastAPI endpoint with Pydantic v2 validation and a bounded error-feedback retry loop.

---

## 📦 Frozen Experiment V1 (`2026-12-04`)

- **Manifest:** [experiments/v1/manifest.json](experiments/v1/manifest.json) | **Config:** [experiments/v1/config.json](experiments/v1/config.json) | **Checksums:** [experiments/v1/checksums.sha256](experiments/v1/checksums.sha256)
- **Training Checkpoint Identifier:** `Qwen/Qwen2.5-3B-Instruct` (fine-tuning has not started)
- **Baseline Model Identifier:** Ollama `qwen2.5:3b` (`Q4_K_M` GGUF, ID `357c53fb659c`, blob `sha256-5ee4f07cdb9beadbbb293e85803c569b01bd37ed059d2715faa7bb405f31caa6`). Shares `Qwen2.5-3B-Instruct` architecture, ChatML template, and 151,936-token Qwen2 tokenizer; differs from the FP16/BF16 Hugging Face checkpoint by `Q4_K_M` 4-bit quantization.
- **Evaluation Configuration:** `eval/evaluate.py`, `model=qwen2.5:3b`, `temperature=0.0`, `seed=42`, `250` prompts (`python eval/evaluate.py --model qwen2.5:3b --out eval/results_base_v1.json`).
- **Regression Tests:** `python -m pytest -v` (`tests/test_prepare_data.py`) — **5/5 passed**.

### Verified V1 Dataset Statistics & Category Distribution

| Split | Total Rows | HF Hermes Tool Calls | Synthetic Tool Calls | Synthetic JSON Extract | Missing-Info Refusals |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `train.jsonl` | 2,000 (80%) | 371 (18.6%) | 812 (40.6%) | 512 (25.6%) | 305 (15.2%) |
| `val.jsonl` | 250 (10%) | 51 (20.4%) | 100 (40.0%) | 62 (24.8%) | 37 (14.8%) |
| `test.jsonl` | 250 (10%) | 45 (18.0%) | 108 (43.2%) | 64 (25.6%) | 33 (13.2%) |
| **TOTAL** | **2,500** | **467 (18.7%)** | **1,020 (40.8%)** | **638 (25.5%)** | **375 (15.0%)** |

---

## 📈 Benchmark Results (`test.jsonl` — 250 Locked Prompts)

Evaluated locally on an **NVIDIA RTX 4050 (6 GB VRAM)** via Ollama at `temperature=0.0`, `seed=42`:

| Metric | Experiment V1 Base (`results_base_v1.json`) | QLoRA SFT (`qwen2.5-3b-sft`) | SFT + DPO (`qwen2.5-3b-dpo`) |
| :--- | :---: | :---: | :---: |
| **Valid JSON Rate** | **81.2%** | *Pending* | *Pending* |
| **Exact Key + Value Match** | **0.0%** | *Pending* | *Pending* |
| **Refusal Precision** | **36.7%** *(36.71%)* | *Pending* | *Pending* |
| **Refusal Recall** | **87.9%** *(87.88%)* | *Pending* | *Pending* |
| **Refusal F1 Score** | **51.8%** *(51.79%)* | *Pending* | *Pending* |
| **Avg Latency / Prompt** | **3,046 ms** | *Pending* | *Pending* |
| **Throughput** | **64.1 tokens/sec** | *Pending* | *Pending* |

### Baseline Diagnostic Findings
1. **Zero Schema Alignment (`0.0%` Exact Match):** Without fine-tuning, `qwen2.5:3b` invents arbitrary JSON keys and wraps ~18.8% of responses in markdown fences or conversational text.
2. **Poorly Calibrated Refusals (`51.8%` F1):** On the clean V1 test split, the base model predicted 79 refusals against 33 ground-truth missing-info cases (29 true positives, 50 false positives where it refused answerable prompts, and 4 false negatives where it hallucinated missing parameters).

---

## 🚀 Quickstart (Reproducing Current Progress)

### 1. Prerequisites
- Python 3.11+ (`pip install datasets requests`)
- [Ollama](https://ollama.com/download) installed locally (`ollama pull qwen2.5:3b`)

### 2. Inspect / Regenerate Dataset Splits
```bash
python scripts/prepare_data.py
```

### 3. Run Local Evaluation Harness
```bash
python eval/evaluate.py --model qwen2.5:3b --out eval/results_base_v1.json
```

### 4. Run Regression Tests & Verify V1 Checksums
```bash
python -m pytest -v
```

---

## 🛠️ Tech Stack
- **Data & Evaluation:** Python, Hugging Face `datasets`, Ollama REST API
- **Post-Training (Phase 3):** PyTorch, Hugging Face `TRL` (`SFTTrainer`, `DPOTrainer`), `PEFT` (QLoRA), `Unsloth`, `bitsandbytes`
- **Local Serving & Validation (Phase 5):** Ollama (`GGUF Q4_K_M`), FastAPI, Pydantic v2, Pytest