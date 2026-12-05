# Experiment V1 — Controlled Evaluation & SFT Comparison Report

- **Generated:** `2026-12-05T08:42:57.523460+00:00`
- **Base Model:** `Qwen/Qwen2.5-3B-Instruct` (revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`)
- **SFT Adapter:** `/content/drive/MyDrive/slm-finetune/experiments/sft_v1/adapter` (PEFT LoRA, read-only inference)
- **Test Dataset:** `/content/drive/MyDrive/slm-finetune/experiments/v1/dataset/test.jsonl` (`250` frozen examples, SHA-256 `5073903043296699...`)
- **Controlled Runtime & Settings:** Hugging Face `transformers` + `peft`, `4bit_nf4`, `float16`, `temperature=0.0`, `seed=42`, `max_new_tokens=512`

> **Runtime & Quantization Note:** The original baseline in `eval/results_base_v1.json` ran via **Ollama (`qwen2.5:3b`, `Q4_K_M` GGUF, `llama.cpp` runtime and Go chat template)**. The controlled comparison below runs **both** the untrained base model and the trained SFT V1 adapter inside the **identical Hugging Face + PEFT (`4-bit NF4`, `torch.float16`, exact pinned tokenizer/chat template)** runtime so SFT gains are measured without runtime or quantization confounders.

## 1. Controlled Hugging Face Comparison (Base vs SFT V1)

| Metric | HF Base (`Qwen2.5-3B-Instruct` NF4) | HF SFT V1 (`Base + PEFT Adapter`) | Controlled Delta (SFT - Base) |
| :--- | :---: | :---: | :---: |
| **Valid JSON Rate** | 81.60% | **100.00%** | +18.40% |
| **Exact Key + Value Match** | 0.00% | **96.00%** | +96.00% |
| **Refusal Precision** | 25.22% | **100.00%** | +74.78% |
| **Refusal Recall** | 87.88% | **100.00%** | +12.12% |
| **Refusal F1** | 39.19% | **100.00%** | +60.81% |
| **GT / Pred / TP Refusals** | 33 / 115 / 29 | 33 / 33 / 33 | — |
| **Avg Latency / Prompt** | 3913.4 ms | 6154.5 ms | +2241.10 ms |
| **Throughput** | 15.76 t/s | 7.53 t/s | -8.23 t/s |

## 2. Category Breakdown (Controlled HF Base vs HF SFT V1)

| Category | Test Rows | HF Base Valid JSON / Exact Match | HF SFT V1 Valid JSON / Exact Match |
| :--- | :---: | :---: | :---: |
| `hf_hermes` | 45 | 0.00% / 0.00% | **100.00% / 86.67%** |
| `refusal` | 33 | 96.97% / 0.00% | **100.00% / 87.88%** |
| `synth_json_extract` | 64 | 100.00% / 0.00% | **100.00% / 100.00%** |
| `synth_tool_call` | 108 | 100.00% / 0.00% | **100.00% / 100.00%** |

## 3. Original Deployment Baseline Reference (Ollama `Q4_K_M` — Non-Comparable Runtime)

Recorded separately in `eval/results_base_v1.json` (`qwen2.5:3b`, Ollama `Q4_K_M` GGUF, `llama.cpp` runtime):

| Metric | Ollama Base V1 (`qwen2.5:3b` `Q4_K_M`) |
| :--- | :---: |
| **Valid JSON Rate** | 81.20% |
| **Exact Key + Value Match** | 0.00% |
| **Refusal Precision / Recall / F1** | 36.71% / 87.88% / 51.79% |
| **Avg Latency / Throughput** | 3046.4 ms / 64.11 t/s |
