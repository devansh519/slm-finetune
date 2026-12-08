# Controlled Three-Way Evaluation — HF Base vs. SFT V1 vs. DPO V1

- **Generated:** `2026-12-07T17:40:24.245258+00:00`
- **Base Model:** `Qwen/Qwen2.5-3B-Instruct` (revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`)
- **SFT Adapter:** `/content/drive/MyDrive/slm-finetune/experiments/sft_v1/adapter`
- **DPO Adapter:** `/content/drive/MyDrive/slm-finetune/experiments/dpo_v1/adapter` (verified policy != SFT, max tensor diff `0.00959594`)
- **Frozen Test Set:** `/content/drive/MyDrive/slm-finetune/experiments/v1/dataset/test.jsonl` (`250` examples, SHA-256 `5073903043296699942be06b68cb17b916a1eb9aae2305b0670a214c7f326e04`)
- **Decoding & Quantization:** `4bit_nf4`, `float16`, `temperature=0.0`, `do_sample=False`, `seed=42`, `max_new_tokens=512`

## 1. Overall Metrics (250 Frozen Test Examples)

| Metric | HF Base | HF SFT V1 | HF DPO V1 | Delta (DPO - SFT) | Delta (DPO - Base) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Valid JSON (%)** | 81.60% | 100.00% | **99.60%** | -0.40% | +18.00% |
| **Exact Match (%)** | 0.00% | 96.00% | **95.60%** | -0.40% | +95.60% |
| **Refusal Precision (%)** | 25.22% | 100.00% | **100.00%** | +0.00% | +74.78% |
| **Refusal Recall (%)** | 87.88% | 100.00% | **100.00%** | +0.00% | +12.12% |
| **Refusal F1 (%)** | 39.19% | 100.00% | **100.00%** | +0.00% | +60.81% |
| **Avg Latency (ms)** | 3825.5 | 5993.5 | 5994.1 | +0.60 ms | +2168.60 ms |
| **Throughput (tok/s)** | 16.24 | 7.72 | 7.73 | +0.01 t/s | -8.51 t/s |

## 2. Auxiliary Tool-Call Schema Correctness (`synth_tool_call` + `hf_hermes`)

| Model | Tool Examples | Valid JSON (%) | Schema-Valid Tool Call (%) | Exact Match (%) |
| :--- | :---: | :---: | :---: | :---: |
| HF Base | 153 | 70.59% | 0.00% | 0.00% |
| HF SFT V1 | 153 | 100.00% | 100.00% | 96.08% |
| HF DPO V1 | 153 | 99.35% | 99.35% | 95.42% |

## 3. Category-Wise Breakdown (Valid JSON / Exact Match)

| Category | Rows | HF Base | HF SFT V1 | HF DPO V1 | DPO vs SFT Exact Delta |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `hf_hermes` | 45 | 0.00% / 0.00% | 100.00% / 86.67% | 97.78% / 84.44% | -2.23% |
| `refusal` | 33 | 96.97% / 0.00% | 100.00% / 87.88% | 100.00% / 87.88% | +0.00% |
| `synth_json_extract` | 64 | 100.00% / 0.00% | 100.00% / 100.00% | 100.00% / 100.00% | +0.00% |
| `synth_tool_call` | 108 | 100.00% / 0.00% | 100.00% / 100.00% | 100.00% / 100.00% | +0.00% |

## 4. Row-Level Exact Match Changes (SFT V1 -> DPO V1)

- **Improved (SFT miss -> DPO exact match):** `0` rows
- **Regressed (SFT exact match -> DPO miss):** `1` rows

## 5. Runtime & GPU Peak Memory

| Model | Eval Runtime (s) | Peak Allocated VRAM (GB) |
| :--- | :---: | :---: |
| HF Base | 956.86 | 2.07 |
| HF SFT V1 | 1498.83 | 2.24 |
| HF DPO V1 | 1498.97 | 2.35 |
