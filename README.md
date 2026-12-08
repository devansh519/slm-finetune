# Schema-Align SLM: QLoRA SFT & DPO for Structured JSON and Tool Calling

Post-training and controlled evaluation pipeline adapting **Qwen2.5-3B-Instruct** with **QLoRA Supervised Fine-Tuning (SFT)** and **Direct Preference Optimization (DPO)** for strict raw JSON schema compliance, accurate function calling, and reliable missing-information refusals.

> **Project Status:** Dataset freeze, QLoRA SFT V1, DPO V1 preference alignment, controlled 3-way Hugging Face evaluation, and SFT-vs-DPO failure analysis are complete. GGUF export, local Ollama serving, and the FastAPI + Pydantic retry guard (`serving/`) are planned next steps; the models in this repository are **experimental research/engineering artifacts and are not production-ready**.

---

## 1. Problem Statement & Objectives

Small 3B-class instruction models often wrap JSON responses in markdown fences, omit or invent required function arguments, or hallucinate parameter values when a user prompt omits critical information. This repository evaluates whether parameter-efficient post-training (**QLoRA SFT -> DPO**) can systematically eliminate those failure modes on a compact model:

1. **Strict Raw JSON Output:** Emit valid, directly parseable JSON objects with no markdown code fences, `<tool_call>` wrapper tags, or conversational filler.
2. **Accurate Tool Selection & Schema Compliance:** Extract grounded arguments matching function signatures from both synthetic schemas and `NousResearch/hermes-function-calling-v1`.
3. **Calibrated Missing-Information Refusals:** Refuse underspecified requests cleanly (`{"error": "missing_info", "detail": "..."}`) without fabricating missing fields.
4. **Controlled Evaluation & Reproducibility:** Isolate train/validation/test splits via SHA-256 verification and benchmark **Base**, **SFT V1**, and **DPO V1** under identical quantization and decoding settings.

---

## 2. Model & Technical Stack

- **Base Model:** [`Qwen/Qwen2.5-3B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) (pinned revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`)
- **Training Stack (Google Colab T4):** Python `3.13.16`, PyTorch `2.14.1+cu130`, Transformers `4.57.6`, TRL `0.29.1`, PEFT `0.22.0`, `bitsandbytes` `0.50.2`, Accelerate `1.16.0`, Datasets `4.8.5` (pinned ranges in [`training/requirements-colab.txt`](training/requirements-colab.txt))
- **Data Validation & Testing:** `pytest`, `pyyaml`, custom schema/refusal validators and SHA-256 manifest checks
- **Local Serving Stack (Planned):** Ollama (`GGUF`) + FastAPI + Pydantic v2 (`serving/` is currently empty)

---

## 3. Training Methodology

### Base Model, Revision & Hardware Environment
- Both SFT and DPO start from the exact pinned checkpoint **`Qwen/Qwen2.5-3B-Instruct`** at revision **`aa8e72537993ba99e69dfaafa59ed015b17504d1`**, loaded in **4-bit NF4** (`bnb_4bit_use_double_quant=true`, `bnb_4bit_compute_dtype=float16`, `sdpa` attention).
- Both training runs executed on **Google Colab NVIDIA Tesla T4 (`14.56 GB` VRAM)**.

### Stage 1 — QLoRA Supervised Fine-Tuning (`sft_v1`)
- Implemented in [`training/sft_train.py`](training/sft_train.py) and [`training/sft_config.yaml`](training/sft_config.yaml) using TRL `SFTTrainer` with **`completion_only_loss=true`** (loss masked on prompt tokens via Qwen ChatML boundaries, `max_length=2304`, `packing=false`).
- LoRA adapters applied across all 7 linear projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) with `r=16`, `lora_alpha=32`, `lora_dropout=0.05` (`29,933,568` trainable parameters).
- Trained on all `2,000` frozen train examples (`500` optimizer steps over `2` epochs, `4,132.25s` runtime; final `train_loss=0.0259`, final validation `eval_loss=0.012861`).

### Stage 2 — QLoRA Direct Preference Optimization (`dpo_v1`)
- Implemented in [`training/dpo_train.py`](training/dpo_train.py) and [`training/dpo_config.yaml`](training/dpo_config.yaml) using TRL `0.29.1` `DPOTrainer`'s native PEFT reference-adapter workflow (`ref_model=None`, creating `"ref"` from `"default"`).
- Initialized from the frozen `sft_v1` adapter. Because TRL `0.29.1` casts quantized PEFT adapters to `bfloat16` during `DPOTrainer.__init__` (incompatible with T4 FP16 training), both `"default"` and `"ref"` weights are restored to FP32 from the pre-trainer SFT V1 snapshot and verified for Step-0 logit parity (`0.0` max diff) prior to stepping.
- Trained on `349` preference pairs (`38` held-out validation pairs) for `1` epoch (`44` optimizer steps, `743.38s` runtime; final `train_loss=0.3228`, final `eval_loss=0.190910`, `eval_rewards/accuracies=1.0`, `eval_rewards/margins=2.0498`).

---

## 4. Dataset

### Frozen Experiment V1 Dataset (`2,500` Examples)
Canonical frozen splits live in [`experiments/v1/dataset/`](experiments/v1/dataset/) alongside [`experiments/v1/manifest.json`](experiments/v1/manifest.json), [`experiments/v1/config.json`](experiments/v1/config.json), and [`experiments/v1/checksums.sha256`](experiments/v1/checksums.sha256) (frozen `2026-12-04`, seed `42`, SHA-256 deduplicated):

| Split | Total Rows | `hf_hermes` | `synth_tool_call` | `synth_json_extract` | `refusal` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| [`train.jsonl`](experiments/v1/dataset/train.jsonl) | 2,000 (80%) | 371 (18.6%) | 812 (40.6%) | 512 (25.6%) | 305 (15.2%) |
| [`val.jsonl`](experiments/v1/dataset/val.jsonl) | 250 (10%) | 51 (20.4%) | 100 (40.0%) | 62 (24.8%) | 37 (14.8%) |
| [`test.jsonl`](experiments/v1/dataset/test.jsonl) | 250 (10%) | 45 (18.0%) | 108 (43.2%) | 64 (25.6%) | 33 (13.2%) |
| **Total** | **2,500** | **467 (18.7%)** | **1,020 (40.8%)** | **638 (25.5%)** | **375 (15.0%)** |

### DPO Preference Dataset (`387` Pairs)
Built by [`scripts/prepare_dpo_data.py`](scripts/prepare_dpo_data.py) and stored in [`experiments/dpo_v1/`](experiments/dpo_v1/) (`90/10` prompt-disjoint split, manifest in [`experiments/dpo_v1/dpo_pairs_manifest.json`](experiments/dpo_v1/dpo_pairs_manifest.json)):
- **Split:** **`349` training pairs** ([`dpo_pairs_train.jsonl`](experiments/dpo_v1/dpo_pairs_train.jsonl)) / **`38` evaluation pairs** ([`dpo_pairs_eval.jsonl`](experiments/dpo_v1/dpo_pairs_eval.jsonl)).
- **Categories:** `complete_refusal` (`114`), `tool_call_correctness` (`93`), `grounded_extraction` (`90`), `contextual_clues` (`90`).
- **Sources:** `379` schema-grounded curated contrast pairs + `8` audited on-policy SFT rollout negatives mined exclusively from `train.jsonl` (after excluding `112` ambiguous/ungrounded HF Hermes rows via `manual_review_flagged`).
- **Strict Split Isolation:** **The frozen `test.jsonl` (and `val.jsonl`) split was never accessed or used to construct DPO preference pairs.** Source lineage is enforced by SHA-256 verification against `experiments/v1/dataset/train.jsonl` (`0` prompt overlap verified).

---

## 5. Training Configuration Summary

| Setting | QLoRA SFT V1 ([`sft_config.yaml`](training/sft_config.yaml)) | QLoRA DPO V1 ([`dpo_config.yaml`](training/dpo_config.yaml)) |
| :--- | :--- | :--- |
| **Trainer / Loss** | TRL `SFTTrainer` (`completion_only_loss=true`) | TRL `DPOTrainer` (`loss_type=sigmoid`, `beta=0.1`) |
| **LoRA / Adapter** | `r=16`, `lora_alpha=32`, `dropout=0.05`, 7 linear modules | Initialized from `sft_v1`; `ref` frozen copy (`trl_native_peft_ref`) |
| **Quantization** | 4-bit NF4, double quant, `float16` compute | 4-bit NF4, double quant, `float16` compute |
| **Sequence Caps** | `max_length=2304` | `max_prompt=1600`, `max_completion=704`, `max_length=2304` |
| **Batch / LR Schedule** | Effective batch `8` (`1 x 8`), `lr=2e-4`, cosine, warmup `0.05` | Effective batch `8` (`1 x 8`), `lr=1e-5`, cosine, warmup `0.10` |
| **Epochs / Steps** | `2` epochs / `500` steps (`paged_adamw_8bit`, `fp16=true`) | `1` epoch / `44` steps (`paged_adamw_8bit`, `fp16=true`) |
| **Best Checkpoint Criterion** | Lowest `eval_loss` (`0.012861`) | Lowest `eval_loss` (`0.190910`) |

---

## 6. Evaluation Methodology

All three models (**HF Base**, **HF SFT V1**, and **HF DPO V1**) were evaluated in one controlled run via [`eval/evaluate_dpo_hf.py`](eval/evaluate_dpo_hf.py) (reusing [`eval/evaluate_hf.py`](eval/evaluate_hf.py)) on Google Colab Tesla T4:
- **Test Split:** Exact 250-example frozen [`experiments/v1/dataset/test.jsonl`](experiments/v1/dataset/test.jsonl) (SHA-256 verified before scoring).
- **Runtime & Decoding Parity:** `Qwen/Qwen2.5-3B-Instruct` (`aa8e72537993ba99e69dfaafa59ed015b17504d1`), 4-bit NF4, FP16 compute, greedy decoding (`temperature=0.0`, `do_sample=False`), `seed=42`, `max_new_tokens=512`.
- **Metrics:** Raw JSON validity (rejects markdown fences and `<tool_call>` wrappers), canonical JSON Exact Match, refusal precision/recall/F1 on `{"error": "missing_info", ...}`, auxiliary tool-call schema validation, latency, and throughput.
- **Adapter Verification Guard:** Confirmed at runtime that loaded `dpo_v1` weights differ from `sft_v1` (`max_abs_diff = 0.00959594`) rather than accidentally evaluating the `ref/` copy.

> **Important Note on the Earlier Ollama Baseline:** [`eval/results_base_v1.json`](eval/results_base_v1.json) (`qwen2.5:3b` `Q4_K_M` GGUF via local Ollama on RTX 4050: `81.20%` Valid JSON, `0.00%` Exact Match, `36.71%` Refusal Precision, `87.88%` Recall, `51.79%` F1, `3,046.4 ms` avg latency, `64.11 tok/s`) is a separate local deployment reference (`llama.cpp` runtime and `Q4_K_M` GGUF quantization). Do **not** compare its accuracy or speed directly against the controlled 4-bit NF4 Hugging Face + PEFT evaluation below.

---

## 7. Results Comparison Table (`test.jsonl` — 250 Examples)

Source: [`experiments/dpo_v1/model_comparison_v1.json`](experiments/dpo_v1/model_comparison_v1.json) and [`experiments/dpo_v1/model_comparison_v1.md`](experiments/dpo_v1/model_comparison_v1.md).

| Metric | Base | SFT | DPO |
|---|---:|---:|---:|
| Valid JSON | 81.60% | 100.00% | 99.60% |
| Exact match | 0.00% | 96.00% | 95.60% |
| Refusal precision | 25.22% | 100.00% | 100.00% |
| Refusal recall | 87.88% | 100.00% | 100.00% |
| Refusal F1 | 39.19% | 100.00% | 100.00% |
| Average latency | 3825.5 ms | 5993.5 ms | 5994.1 ms |
| Throughput | 16.24 tok/s | 7.72 tok/s | 7.73 tok/s |

### Category Breakdown (Valid JSON / Exact Match)

| Category | Rows | Base | SFT | DPO |
| :--- | :---: | :---: | :---: | :---: |
| `hf_hermes` | 45 | 0.00% / 0.00% | 100.00% / 86.67% | 97.78% / 84.44% |
| `refusal` | 33 | 96.97% / 0.00% | 100.00% / 87.88% | 100.00% / 87.88% |
| `synth_json_extract` | 64 | 100.00% / 0.00% | 100.00% / 100.00% | 100.00% / 100.00% |
| `synth_tool_call` | 108 | 100.00% / 0.00% | 100.00% / 100.00% | 100.00% / 100.00% |

---

## 8. SFT vs. DPO Findings & Model Selection

Detailed per-example audit: [`experiments/dpo_v1/dpo_vs_sft_failure_analysis.md`](experiments/dpo_v1/dpo_vs_sft_failure_analysis.md).

- **247 / 250 (`98.8%`) identical raw outputs:** DPO largely preserved SFT V1 behavior across synthetic JSON extraction (`64/64`), synthetic tool calling (`107/108` raw-identical), and refusal classification (`100.00%` Refusal F1), with `0` exact-match improvements.
- **Breakdown of the 3 differing examples:**
  1. **Row `33` (`synth_tool_call`) — Formatting-only difference:** DPO added a single space before the outer closing brace (`} }` vs. `}}`). Parsed JSON and exact match (`True`) are unchanged.
  2. **Row `52` (`refusal`) — Equivalent wording variation:** DPO appended `"to draft an email"` to the refusal reason (`26` vs. `22` tokens); both models refused cleanly and identified the missing fields.
  3. **Row `206` (`hf_hermes`) — Genuine JSON truncation/regression:** DPO generated an exact `486`-character prefix of SFT's `487`-character `calculate_optimal_routes` payload (`169` vs. `170` tokens, well below `max_new_tokens=512`) and emitted EOS after two closing braces (`}}`) instead of three (`}}}`). Missing the final root `}` broke JSON parsing (`Valid JSON: False`, `Tool Schema Valid: False`).
- **Model Selection Conclusion:** **SFT V1 remains the recommended primary model** (`100.00%` Valid JSON, `100.00%` Tool Schema Validity across `153/153` tool rows, `100.00%` Refusal F1, `96.00%` Exact Match). **DPO V1 is retained as an experimental comparison artifact** rather than promoted over SFT V1.

---

## 9. Repository Structure

```text
slm-finetune/
├── .gitignore
├── GEMINI.md                                  # Project-level split-isolation invariants
├── README.md
├── eval/
│   ├── comparison_v1.md                       # Base vs SFT V1 HF report
│   ├── evaluate.py                            # Local Ollama evaluation harness
│   ├── evaluate_dpo_hf.py                     # Controlled 3-way HF evaluation (Base/SFT/DPO)
│   ├── evaluate_hf.py                         # Controlled HF Base vs SFT evaluation
│   ├── results_base_v1.json                   # Original Ollama Q4_K_M deployment baseline
│   └── results_sft_v1.json                    # HF Base vs SFT V1 per-example predictions
├── experiments/
│   ├── v1/                                    # Frozen V1 split, config, manifest & checksums
│   │   ├── baseline/results_base_v1.json      # Canonical copy of Ollama V1 baseline
│   │   ├── dataset/{train,val,test}.jsonl     # Frozen 2,000 / 250 / 250 splits
│   │   ├── checksums.sha256                   # SHA-256 verification manifest
│   │   ├── config.json
│   │   └── manifest.json
│   ├── sft_v1/                                # SFT V1 configs, metrics & error analysis (adapters/checkpoints gitignored)
│   │   ├── effective_config.json
│   │   ├── error_analysis_v1.md
│   │   ├── preprocessing_report.json
│   │   ├── training_logs.json
│   │   └── val_metrics.json
│   └── dpo_v1/                                # DPO V1 pairs, manifests, eval reports & audit (adapters/checkpoints/rollouts gitignored)
│       ├── dpo_eval_metrics.json
│       ├── dpo_pairs_eval.jsonl
│       ├── dpo_pairs_manifest.json
│       ├── dpo_pairs_train.jsonl
│       ├── dpo_phase_4_5_report.md
│       ├── dpo_phase_4_7_audit.md
│       ├── dpo_preparation_report.md
│       ├── dpo_quality_audit.md
│       ├── dpo_training_logs.json
│       ├── dpo_vs_sft_failure_analysis.md
│       ├── model_comparison_v1.json
│       ├── model_comparison_v1.md
│       ├── results_dpo_v1.json
│       ├── training_effective_config.json
│       └── training_package_versions.json
├── notebooks/
│   ├── 01_sft_training.ipynb                  # Colab T4: SFT V1 training & eval
│   ├── 02_dpo_training.ipynb                  # Colab T4: DPO V1 preflight, smoke test & training
│   ├── 03_dpo_evaluation.ipynb                # Colab T4: 3-way controlled evaluation
│   ├── SLM_Phase_4_6_Rollouts.ipynb           # Colab T4: Phase 4.6 SFT rollout mining
│   └── SLM_Phase_4_8_Remaining_Rollouts.ipynb # Colab T4: Phase 4.8 remaining rollout mining
├── scripts/
│   ├── analyze_sft_rollouts.py                # Rollout error classification against train ground truth
│   ├── prepare_data.py                        # Frozen V1 dataset builder (HF Hermes + synthetic)
│   ├── prepare_dpo_data.py                    # DPO preference dataset builder, rollout miner & validator
│   └── prepare_sft_data.py                    # Qwen ChatML preprocessing & boundary validation
├── serving/                                   # Planned FastAPI + Pydantic serving wrapper (empty)
├── tests/
│   ├── __init__.py
│   ├── test_dpo_preprocessing.py
│   ├── test_dpo_training.py
│   ├── test_eval_dpo_hf.py
│   ├── test_eval_hf.py
│   ├── test_prepare_data.py
│   ├── test_sft_preprocessing.py
│   └── test_sft_rollout_analysis.py
└── training/
    ├── dpo_config.yaml
    ├── dpo_train.py
    ├── requirements-colab.txt
    ├── sft_config.yaml
    └── sft_train.py
```

---

## 10. Reproduction Instructions

### Local CPU / Development Environment
Run dataset checks, configuration preflights, DPO pair validation, and tests locally (does not require a GPU; `test_sft_preprocessing.py` expects cached/accessible Hugging Face tokenizer files if not using `--local-files-only`):

```bash
# 1. Run full unit & integrity test suite (47 tests)
python -m pytest -v

# 2. Verify SFT preprocessing without writing artifacts
python scripts/prepare_sft_data.py --config training/sft_config.yaml --dry-run

# 3. Validate DPO configuration & finalized 349 / 38 preference datasets (no training)
python training/dpo_train.py --config training/dpo_config.yaml --mode validate

# 4. Validate SFT configuration & preprocessed data (requires local SFT preprocessed files)
python training/sft_train.py --config training/sft_config.yaml --mode validate

# 5. Regenerate duplicate processed splits into data/processed/ (optional; canonical splits live in experiments/v1/dataset/)
python scripts/prepare_data.py

# 6. Optional: Run local Ollama deployment baseline against frozen test split
python eval/evaluate.py --model qwen2.5:3b --data experiments/v1/dataset/test.jsonl --out eval/results_base_v1.json
```

### Google Colab (NVIDIA Tesla T4 GPU)
GPU training, rollout mining, and 4-bit NF4 controlled HF evaluation require Colab T4 dependencies (`pip install -r training/requirements-colab.txt` on a CUDA runtime). Use the notebooks under [`notebooks/`](notebooks/) or the CLI equivalents below:

```bash
# Training (explicit --confirm-train guard required)
python training/sft_train.py --config training/sft_config.yaml --mode train --confirm-train
python training/dpo_train.py --config training/dpo_config.yaml --mode train --confirm-train

# Controlled HF Base vs SFT evaluation (writes eval/results_sft_v1.json & comparison_v1.md)
python eval/evaluate_hf.py

# Controlled 3-way HF Base vs SFT V1 vs DPO V1 evaluation (writes experiments/dpo_v1/results_dpo_v1.json & model_comparison_v1.{json,md})
python eval/evaluate_dpo_hf.py
```

---

## 11. Limitations & Future Improvements

- **Not Production-Ready:** Adapters are unmerged QLoRA research checkpoints (`~6.0s` per response under unmerged 4-bit HF+PEFT inference on T4), and the local `serving/` FastAPI + Pydantic validation/retry layer is not yet implemented.
- **Isolated Multi-Nested JSON Vulnerability:** Row `206` demonstrated that greedy decoding without grammar constraints can emit EOS one closing brace too early on deeply nested (`}}}`) objects.
- **Remaining SFT Non-EM Cases:** All `10` SFT V1 exact-match misses on `test.jsonl` are valid JSON (`6` `hf_hermes` free-text/filepath variations and `4` `refusal` wording variations); DPO V1 did not improve exact match over SFT V1.
- **Planned Next Steps:**
  1. Enforce JSON grammar / constrained decoding or closing-brace post-validation at inference time.
  2. Merge the recommended **SFT V1** LoRA adapter into base weights, quantize to GGUF (`Q4_K_M`), and benchmark local Ollama latency/accuracy on RTX 4050.
  3. Implement the FastAPI + Pydantic schema guard & bounded retry service in `serving/`.
