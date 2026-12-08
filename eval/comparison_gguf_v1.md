# Local GGUF Evaluation Report — Ollama `schema-align-sft:latest` (`Q4_K_M`)

- **Generated:** `2026-12-08T17:33:34.912527+00:00`
- **Ollama Model:** `schema-align-sft:latest` (`http://127.0.0.1:11434`, `Q4_K_M` GGUF)
- **Frozen Test Set:** `C:\Users\DEVANSH\Desktop\slm-finetune\experiments\v1\dataset\test.jsonl` (`250` examples, SHA-256 `5073903043296699942be06b68cb17b916a1eb9aae2305b0670a214c7f326e04`)
- **Generation Options:** `temperature=0.0`, `seed=42`, `num_predict=512` (`tools` array not passed; prompt `messages[:-1]` passed unchanged)
- **Warm-up Run (Unscored):** `succeeded=True`, `latency_ms=3278.5`, `decode_tps=23.33`

## 1. Same-Runtime Comparison: Ollama Base (`Q4_K_M`) vs. Ollama SFT (`Q4_K_M`)

| Metric | Ollama Base V1 (`qwen2.5:3b`) | Ollama SFT (`schema-align-sft:latest`) | Delta (SFT - Base) |
| :--- | :---: | :---: | :---: |
| **Valid JSON (%)** | 81.20% | **99.60%** | +18.40% |
| **Exact Match (%)** | 0.00% | **95.20%** | +95.20% |
| **Refusal Precision (%)** | 36.71% | **100.00%** | +63.29% |
| **Refusal Recall (%)** | 87.88% | **96.97%** | +9.09% |
| **Refusal F1 (%)** | 51.79% | **98.46%** | +46.67% |
| **Avg Latency (HTTP wall ms)** | 3046.4 ms | 3372.4 ms | +326.00 ms |
| **Median Latency (HTTP wall ms)** | — | 2321.7 ms | — |
| **Decode-Only Throughput (t/s)** | 64.11 t/s | 22.09 t/s | -42.02 t/s |

## 2. Separate Cross-Runtime Accuracy Reference: HF SFT V1 (`4-bit NF4`, Colab T4)

> **Cross-Runtime Caveat:** `HF SFT V1` ([eval/results_sft_v1.json](results_sft_v1.json)) ran unmerged LoRA adapters in Hugging Face + PEFT (`4-bit NF4`, `float16`, Colab T4) with Jinja `apply_chat_template`, whereas `Ollama SFT` ran merged `Q4_K_M` GGUF in `llama.cpp` locally. Accuracy figures serve as a quantization-preservation reference; latency and throughput are **not** directly comparable across runtimes.

| Metric | HF SFT V1 (Reference Accuracy) | Ollama SFT (`Q4_K_M`) | Delta (GGUF - HF Ref) |
| :--- | :---: | :---: | :---: |
| **Valid JSON (%)** | 100.00% | 99.60% | -0.40% |
| **Exact Match (%)** | 96.00% | 95.20% | -0.80% |
| **Refusal Precision (%)** | 100.00% | 100.00% | +0.00% |
| **Refusal Recall (%)** | 100.00% | 96.97% | -3.03% |
| **Refusal F1 (%)** | 100.00% | 98.46% | -1.54% |

## 3. Category-Wise Breakdown (`Valid JSON / Exact Match`)

| Category | Rows | Ollama Base (`Q4_K_M`) | Ollama SFT (`Q4_K_M`) | HF SFT V1 (Ref) |
| :--- | :---: | :---: | :---: | :---: |
| `hf_hermes` | 45 | 0.00% / 0.00% | **97.78% / 84.44%** | 100.00% / 86.67% |
| `refusal` | 33 | 96.97% / 0.00% | **100.00% / 84.85%** | 100.00% / 87.88% |
| `synth_json_extract` | 64 | 98.44% / 0.00% | **100.00% / 100.00%** | 100.00% / 100.00% |
| `synth_tool_call` | 108 | 100.00% / 0.00% | **100.00% / 100.00%** | 100.00% / 100.00% |

- **Tool-Call Schema Validity (`synth_tool_call` + `hf_hermes`):** `152/153` (`99.35%`), Exact Match `146/153` (`95.42%`).

## 4. Latency, Throughput & Timing Methodology

| Measure | Value | Definition |
| :--- | :---: | :--- |
| **Avg HTTP Wall Latency** | `3372.4 ms` | End-to-end `/api/chat` client wall time (excludes unscored warm-up) |
| **Median HTTP Wall Latency** | `2321.7 ms` | Median `/api/chat` wall latency across `250` examples |
| **Avg Decode-Only Throughput** | `22.09 t/s` | Mean per-row `eval_count / eval_duration * 1e9` (decode-only, excludes prefill) |
| **Aggregate Decode-Only Throughput** | `21.85 t/s` | Total `eval_count` / total `eval_duration` across scored rows |
| **Prompt / Generated Token Totals** | `52710` / `11514` | Sum of Ollama `prompt_eval_count` and `eval_count` |
| **Total Eval Duration (Decode / Wall)** | `526.93 s` / `843.12 s` | Summed Ollama `eval_duration` vs. total Python loop wall clock |

## 5. Failures, Errors & Limitations

- **Inference / HTTP Errors:** `0` row(s).
- **Invalid Raw JSON Rows:** `1` / `250`.
- **Non-Exact-Match Rows:** `12` / `250`.
- **Limitations:** Raw `json.loads()` exact-match penalizes semantically acceptable free-text paraphrases in `hf_hermes` and `refusal`. In addition, [Modelfile](../Modelfile) relies on GGUF-embedded Jinja chat formatting and EOS stopping (`<|im_end|>`) without explicit `PARAMETER stop` lines, and `num_predict=512` caps generation length consistently with `HF SFT V1` (`max_new_tokens=512`).
