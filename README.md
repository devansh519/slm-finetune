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
│   ├── v1/                   # Frozen Experiment V1 dataset, manifest, configuration, and checksums (2026-12-04)
│   │   ├── manifest.json     # V1 metadata, lineage, and validation status
│   │   ├── config.json       # Generation & evaluation parameters (seed=42, temp=0.0)
│   │   ├── checksums.sha256  # Verified SHA-256 checksums for V1 artifacts & scripts
│   │   ├── dataset/          # Frozen copies of train/val/test JSONL splits
│   │   └── baseline/         # Frozen results_base_v1.json
│   └── sft_v1/               # Completed QLoRA SFT V1 run artifacts
│       └── adapter/          # Trained PEFT LoRA adapter (backed up to Google Drive)
├── scripts/
│   ├── prepare_data.py       # HF Hermes parser, synthetic generator, SHA-256 deduplicator & validator
│   └── prepare_sft_data.py   # Prompt-completion preprocessing & boundary validation for SFT
├── tests/
│   ├── test_prepare_data.py  # Dataset generation regression suite
│   ├── test_sft_preprocessing.py # SFT preprocessing & loss-masking tests
│   └── test_eval_hf.py       # Controlled HF/PEFT scoring & test-isolation tests
├── eval/
│   ├── evaluate.py           # Local Ollama evaluation harness (JSON validity, Exact Match, Refusal P/R/F1, latency)
│   ├── evaluate_hf.py        # Controlled Hugging Face + PEFT Base vs SFT evaluator
│   ├── results_base_v1.json  # Original Ollama Q4_K_M deployment baseline (untrained qwen2.5:3b)
│   ├── results_sft_v1.json   # Controlled HF+PEFT Base vs SFT V1 evaluation results
│   └── comparison_v1.md      # Base vs SFT V1 comparison report
├── training/                 # QLoRA SFT training implementation and configuration (`sft_train.py`, `sft_config.yaml`)
├── notebooks/
│   └── 01_sft_training.ipynb # Google Colab Tesla T4 training and evaluation workflow
├── serving/                  # FastAPI + Pydantic validation & retry service (planned)
└── GEMINI.md                 # Project invariants & split-isolation rules
```

---

## 📊 Current Progress & Roadmap

- [x] **Phase 0 — Project Setup & Context Guardrails:** Configured repository structure, `.gitignore`, and `GEMINI.md` rules enforcing strict train/val/test isolation.
- [x] **Phase 1 — Dataset Generation, Validation & Experiment V1 Freeze (`scripts/prepare_data.py`):**
  - Combined `NousResearch/hermes-function-calling-v1` with synthetic tool-calling, JSON extraction, and missing-info refusal examples into **2,500** unique rows (**2,000** train / **250** val / **250** test, `80/10/10`, seed `42`).
  - Frozen on **2026-12-04** with all dataset SHA-256 checksums verified — see [experiments/v1/manifest.json](experiments/v1/manifest.json) and [experiments/v1/checksums.sha256](experiments/v1/checksums.sha256).
- [x] **Phase 2 — Base Model Evaluation (`eval/evaluate.py`):**
  - Benchmarked untrained `qwen2.5:3b` (`Q4_K_M`, `temperature=0.0`, `seed=42`) locally on all 250 locked V1 test prompts via Ollama (`eval/results_base_v1.json`).
- [x] **Phase 3A — QLoRA SFT Implementation, Colab T4 Training & Controlled Evaluation (`training/`, `notebooks/01_sft_training.ipynb`, `eval/evaluate_hf.py`):**
  - Trained `Qwen/Qwen2.5-3B-Instruct` with 4-bit NF4 QLoRA (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`, all 7 attention/MLP projections) on Google Colab Tesla T4 16 GB (`500` optimizer steps, final training loss `0.0027`, final validation loss `0.012861`).
  - Backed up the trained LoRA adapter (`experiments/sft_v1/adapter/`) to Google Drive.
  - Completed controlled Hugging Face + PEFT Base vs SFT V1 evaluation (`eval/results_sft_v1.json`) and generated the comparison report (`eval/comparison_v1.md`).
- [ ] **Phase 3B — Error Audit & DPO Alignment (Upcoming — Not Started):**
  - Audit the 10 SFT V1 exact-match failures.
  - Design DPO preference dataset (from `train.jsonl` rollouts only — never `val.jsonl` or `test.jsonl`).
  - Train DPO model and run Base vs SFT vs DPO evaluation.
- [ ] **Phase 4 — GGUF Quantization & Local Ollama Deployment (Upcoming):**
  - Export merged weights to GGUF and deploy locally via Ollama.
- [ ] **Phase 5 — Production FastAPI Wrapper (Upcoming):**
  - Build FastAPI + Pydantic validation and bounded retry guard.

---

## 📦 Frozen Experiment V1 (`2026-12-04`)

- **Manifest:** [experiments/v1/manifest.json](experiments/v1/manifest.json) | **Config:** [experiments/v1/config.json](experiments/v1/config.json) | **Checksums:** [experiments/v1/checksums.sha256](experiments/v1/checksums.sha256)
- **Dataset Summary:** **2,500** examples total (**2,000** train / **250** val / **250** test, `80/10/10` split, seed `42`) sourced from `NousResearch/hermes-function-calling-v1` plus synthetic tool-calling, JSON extraction, and refusal examples; frozen on **2026-12-04** with all checksums verified.
- **Training Checkpoint Identifier:** `Qwen/Qwen2.5-3B-Instruct` (revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`)
- **Ollama Baseline Reference Identifier:** Ollama `qwen2.5:3b` (`Q4_K_M` GGUF, ID `357c53fb659c`). Shares `Qwen2.5-3B-Instruct` architecture, ChatML template, and tokenizer, but runs in a separate GGUF/`llama.cpp` runtime.
- **Evaluation Configurations:**
  - Controlled HF + PEFT (`eval/evaluate_hf.py`): `Qwen/Qwen2.5-3B-Instruct` (`4-bit NF4`, `FP16` compute, greedy `temperature=0.0`, `seed=42`, `250` frozen test prompts) -> [eval/results_sft_v1.json](eval/results_sft_v1.json) & [eval/comparison_v1.md](eval/comparison_v1.md).
  - Original Ollama Deployment Baseline (`eval/evaluate.py`): `qwen2.5:3b` (`Q4_K_M`, `temperature=0.0`, `seed=42`, `250` prompts) -> [eval/results_base_v1.json](eval/results_base_v1.json).

### Verified V1 Dataset Statistics & Category Distribution

| Split | Total Rows | HF Hermes Tool Calls | Synthetic Tool Calls | Synthetic JSON Extract | Missing-Info Refusals |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `train.jsonl` | 2,000 (80%) | 371 (18.6%) | 812 (40.6%) | 512 (25.6%) | 305 (15.2%) |
| `val.jsonl` | 250 (10%) | 51 (20.4%) | 100 (40.0%) | 62 (24.8%) | 37 (14.8%) |
| `test.jsonl` | 250 (10%) | 45 (18.0%) | 108 (43.2%) | 64 (25.6%) | 33 (13.2%) |
| **TOTAL** | **2,500** | **467 (18.7%)** | **1,020 (40.8%)** | **638 (25.5%)** | **375 (15.0%)** |

---

## 🛠️ QLoRA SFT V1 Training Summary (`experiments/sft_v1/`)

| Parameter | Configuration / Result |
| :--- | :--- |
| **Base Model** | `Qwen/Qwen2.5-3B-Instruct` |
| **Training Platform** | Google Colab Tesla T4 (16 GB) |
| **Method & Quantization** | QLoRA SFT (`4-bit NF4`, `FP16` compute dtype) |
| **LoRA Config** | `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, all 7 attention/MLP projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) |
| **Optimization** | Effective batch size `8` (`1 × 8`), `2` epochs, `lr=2e-4`, `paged_adamw_8bit`, gradient checkpointing enabled |
| **Optimizer Steps** | `500` |
| **Final Training Loss** | **0.0027** |
| **Final Validation Loss** | **0.012861** |
| **Saved Adapter** | [experiments/sft_v1/adapter/](experiments/sft_v1/adapter/) |

---

## 📈 Benchmark Results (`test.jsonl` — 250 Locked Prompts)

### Controlled Evaluation — Base vs SFT V1 (`eval/results_sft_v1.json`)

Both models were evaluated on the same frozen 250-example test set using the identical Hugging Face + PEFT runtime, 4-bit NF4 quantization, FP16 compute, and greedy decoding (`temperature=0.0`, `seed=42`):

| Metric | Base | SFT V1 |
| :--- | ---: | ---: |
| **Valid JSON** | 81.60% | **100.00%** |
| **Exact Match** | 0.00% | **96.00%** |
| **Refusal Precision** | 25.22% | **100.00%** |
| **Refusal Recall** | 87.88% | **100.00%** |
| **Refusal F1** | 39.19% | **100.00%** |
| **Average Latency** | 3.91 sec | 6.15 sec |
| **Throughput** | 15.76 tokens/sec | 7.53 tokens/sec |

#### Category-wise SFT V1 Exact Match
- **Hermes (`hf_hermes`):** `86.67%` (45 examples)
- **Refusal (`refusal`):** `87.88%` (33 examples)
- **Synthetic JSON extraction (`synth_json_extract`):** `100%` (64 examples)
- **Synthetic tool calling (`synth_tool_call`):** `100%` (108 examples)

#### Controlled Evaluation Findings
1. **100% Valid JSON:** Every SFT prediction parsed cleanly as raw JSON without markdown fences or wrapper text.
2. **96% Exact Match (240 / 250):** Strict exact matching requires identical keys, structure, and values; responses with different keys, structures, or values are penalized even when some may be semantically acceptable.
3. **Substantial Structured-Output & Refusal Gains:** SFT lifted exact match from `0.00%` to `96.00%` and refusal F1 from `39.19%` to `100.00%`.
4. **Slower Controlled Inference:** In this controlled Hugging Face + PEFT evaluation (unmerged LoRA adapters in 4-bit NF4), SFT inference was slower (`6.15 sec` / `7.53 tokens/sec`) than the base model (`3.91 sec` / `15.76 tokens/sec`).

### Original Deployment Baseline Reference (Ollama `Q4_K_M` — `eval/results_base_v1.json`)

> **Important Comparison Caveat:** The original Ollama `Q4_K_M` baseline (`qwen2.5:3b` on RTX 4050: `81.2%` Valid JSON, `0.0%` Exact Match, `36.71%` Refusal Precision, `87.88%` Recall, `51.79%` F1, `3,046 ms` avg latency, `64.11 tokens/sec`) is a separate deployment reference. Do **not** compare its latency or throughput directly with the controlled Hugging Face results because the runtime (`llama.cpp` vs `transformers`+`peft`) and quantization (`Q4_K_M` GGUF vs `4-bit NF4`) differ.

---

## 📁 Key Experiment V1 Artifacts

- `experiments/v1/` — frozen dataset, manifest, configuration, and checksums.
- `experiments/sft_v1/adapter/` — trained LoRA adapter.
- `eval/results_base_v1.json` — original Ollama baseline.
- `eval/results_sft_v1.json` — controlled SFT evaluation.
- `eval/comparison_v1.md` — Base vs SFT report.
- `training/` — training implementation and configuration.
- `notebooks/01_sft_training.ipynb` — Colab training workflow.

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