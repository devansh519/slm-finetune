# Phase 6.4 — DPO V1 vs. SFT V1 Failure Analysis

**Experiment:** Schema-Align SLM (`Qwen/Qwen2.5-3B-Instruct`, revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`)  
**Analyzed Artifacts:** Phase 6.3 Controlled 3-Way Evaluation (`250` frozen test examples)  
**Decoding Configuration:** 4-bit NF4, FP16 compute, `temperature=0.0`, `do_sample=False`, `seed=42`, `max_new_tokens=512`

---

## 1. Executive Summary

Across all **250 frozen test examples**, `HF DPO V1` produced **character-for-character identical output to `HF SFT V1` on 247 / 250 rows (98.8%)** and differed on only **3 / 250 rows (1.2%)**:

1. **Row `33` (`synth_tool_call`) — Benign formatting difference:** DPO inserted a single space before the outer closing brace (`} }` vs. `}}`). Parsed JSON, schema validity, and exact match (`True`) are unaffected.
2. **Row `52` (`refusal`) — Semantically equivalent wording difference:** Both models refused correctly (`{"error": "missing_info", ...}`), and both identified the same missing fields (`recipient email address` and `subject line`). DPO appended `"to draft an email"` (`26` vs. `22` tokens); neither matches the ground truth phrasing verbatim (`exact_match=False` for both).
3. **Row `206` (`hf_hermes`) — Genuine syntactic regression (isolated):** DPO produced an **exact 486-character prefix** of SFT V1's `487`-character output (`169` vs. `170` tokens), emitting EOS (`<|im_end|>`) after two trailing braces (`}}`) instead of three (`}}}`). All tool names, array items, and nested arguments were generated accurately, but the missing root closing brace `}` causes `json.loads()` to fail, dropping `valid_json` (`100.00% -> 99.60%`), `tool_schema_valid` (`100.00% -> 99.35%`), and `exact_match` (`96.00% -> 95.60%`).

**Diagnosis & Recommendation:** DPO V1 introduced **0 exact-match improvements** and **1 isolated syntax regression** (Row `206`), with no qualitative gains over SFT V1 beyond a trivial wording suffix on Row `52`. **`SFT V1` should be retained as the primary candidate for downstream deployment/serving**, while **`DPO V1` should be archived as an experimental baseline** rather than promoted over SFT V1.

---

## 2. Artifact and Checksum Verification

| Artifact | Path | Verified Size / Rows | SHA-256 |
| :--- | :--- | :---: | :--- |
| Frozen Test Dataset | [test.jsonl](file:///c:/Users/DEVANSH/Desktop/slm-finetune/experiments/v1/dataset/test.jsonl) | `250` rows (`284,693` B) | `5073903043296699942be06b68cb17b916a1eb9aae2305b0670a214c7f326e04` |
| Frozen V1 Checksums | [checksums.sha256](file:///c:/Users/DEVANSH/Desktop/slm-finetune/experiments/v1/checksums.sha256) | `13 / 13` matched | Verified `13/13` |
| SFT V1 Predictions | [results_sft_v1.json](file:///c:/Users/DEVANSH/Desktop/slm-finetune/eval/results_sft_v1.json) | `250` rows (`490,072` B) | `ad0f8d37da4fb9d15d782f4ae6bb56875827e619d34953da11bc7b254aace761` |
| DPO V1 Predictions | [results_dpo_v1.json](file:///c:/Users/DEVANSH/Desktop/slm-finetune/experiments/dpo_v1/results_dpo_v1.json) | `250` rows | `53684309be98b37f1ca7cb4dd1fb221d28c7adf7f0e6612766d9034fbe29c3cc` |
| 3-Way Comparison JSON | [model_comparison_v1.json](file:///c:/Users/DEVANSH/Desktop/slm-finetune/experiments/dpo_v1/model_comparison_v1.json) | `10,430` B | `c8252cbbdffac6cfe7c5f111b2a5db594b4fdbb772e44a5c6497fcc115721a70` |
| 3-Way Comparison MD | [model_comparison_v1.md](file:///c:/Users/DEVANSH/Desktop/slm-finetune/experiments/dpo_v1/model_comparison_v1.md) | `2,743` B | `d77d9dd2ab4eea78ae0abdb6c8181bfc0eb263cb90787266fb79974aba9119a` |

### Row-Number Mapping & Cross-Run Consistency
- Both [results_sft_v1.json](file:///c:/Users/DEVANSH/Desktop/slm-finetune/eval/results_sft_v1.json) (`hf_sft_v1["rows"]`) and [results_dpo_v1.json](file:///c:/Users/DEVANSH/Desktop/slm-finetune/experiments/dpo_v1/results_dpo_v1.json) (`rows`) use **1-based row IDs (`1` through `250`)**, mapping deterministically to 0-based indices `0..249` in [test.jsonl](file:///c:/Users/DEVANSH/Desktop/slm-finetune/experiments/v1/dataset/test.jsonl).
- Verification across all `250` rows confirmed **0 prompt mismatches** and **0 ground-truth mismatches** across `test.jsonl`, `results_sft_v1.json`, and `results_dpo_v1.json`.
- `results_dpo_v1["metrics"]` matches `model_comparison_v1["models"]["hf_dpo_v1"]["metrics"]` identically, and `results_sft_v1["hf_sft_v1"]` matches the fresh Phase 6.3 `hf_sft_v1` metrics in [model_comparison_v1.json](file:///c:/Users/DEVANSH/Desktop/slm-finetune/experiments/dpo_v1/model_comparison_v1.json) across every accuracy, category, and refusal metric (`100.0%` valid JSON, `96.0%` exact match, `100.0%` refusal P/R/F1).
- Phase 6.3 also verified that the evaluated DPO adapter differs from SFT V1 (`dpo_vs_sft_max_weight_diff = 0.00959594`).

---

## 3. Detailed Investigation of Row `206` (`hf_hermes`)

- **Test Row ID:** `206` (1-based) -> `test.jsonl` 0-based index `205`
- **Category:** `hf_hermes` (`calculate_optimal_routes`)

### Original User Prompt
> I manage a distribution network for a retail company specializing in consumer electronics. We have multiple urgent orders that need delivery, and I'm seeking assistance to plan the most efficient delivery routes ensuring timely distribution while adhering to vehicle constraints such as capacity and travel limitations. Below are the specific details of our current orders and available delivery vehicles:
>
> Orders:
> - Order ID: O123, Destination: 123 Elm St, Springfield, Weight: 300 kg
> - Order ID: O124, Destination: 456 Oak St, Shelbyville, Weight: 250 kg
>
> Vehicles:
> - Vehicle ID: V001, Capacity: 1200 kg, Starting Location: 789 Maple Rd, Centerville
> - Vehicle ID: V002, Capacity: 800 kg, Starting Location: 1012 Birch Ave, Oakwood
>
> Constraints:
> - Maximum Distance: 1000 km
> - Maximum Delivery Time: 8 hours
>
> Could you please calculate the most efficient delivery routes for these orders using the vehicles at our disposal while considering the provided constraints? We aim to minimize the logistics cost and enhance customer satisfaction through prompt delivery.

### Ground-Truth Assistant Response (`487` chars)
```json
{"name": "calculate_optimal_routes", "arguments": {"orders": [{"order_id": "O123", "destination": "123 Elm St, Springfield", "weight": 300}, {"order_id": "O124", "destination": "456 Oak St, Shelbyville", "weight": 250}], "vehicles": [{"vehicle_id": "V001", "capacity": 1200, "starting_location": "789 Maple Rd, Centerville"}, {"vehicle_id": "V002", "capacity": 800, "starting_location": "1012 Birch Ave, Oakwood"}], "constraints": {"max_distance": 1000, "max_delivery_time": "8 hours"}}}
```

### Model Predictions & Side-by-Side Metrics

| Attribute | HF SFT V1 | HF DPO V1 |
| :--- | :---: | :---: |
| **Output Length (chars / generated tokens)** | `487` chars / `170` tokens | `486` chars / `169` tokens |
| **Latency (ms)** | `22,912.8` | `22,375.0` |
| **Raw JSON Valid (`valid_json`)** | `True` | **`False`** (`not a raw JSON object`) |
| **Tool Schema Valid** | `True` | **`False`** |
| **Exact Match (`exact_match`)** | `True` | **`False`** |
| **Tail 30 Characters** | `ax_delivery_time": "8 hours"}}}` | `ax_delivery_time": "8 hours"}}` |

**HF SFT V1 Prediction (`170` tokens):**
```json
{"name": "calculate_optimal_routes", "arguments": {"orders": [{"order_id": "O123", "destination": "123 Elm St, Springfield", "weight": 300}, {"order_id": "O124", "destination": "456 Oak St, Shelbyville", "weight": 250}], "vehicles": [{"vehicle_id": "V001", "capacity": 1200, "starting_location": "789 Maple Rd, Centerville"}, {"vehicle_id": "V002", "capacity": 800, "starting_location": "1012 Birch Ave, Oakwood"}], "constraints": {"max_distance": 1000, "max_delivery_time": "8 hours"}}}
```

**HF DPO V1 Prediction (`169` tokens):**
```text
{"name": "calculate_optimal_routes", "arguments": {"orders": [{"order_id": "O123", "destination": "123 Elm St, Springfield", "weight": 300}, {"order_id": "O124", "destination": "456 Oak St, Shelbyville", "weight": 250}], "vehicles": [{"vehicle_id": "V001", "capacity": 1200, "starting_location": "789 Maple Rd, Centerville"}, {"vehicle_id": "V002", "capacity": 800, "starting_location": "1012 Birch Ave, Oakwood"}], "constraints": {"max_distance": 1000, "max_delivery_time": "8 hours"}}
```

### Field-by-Field & Semantic Assessment
- **Missing / Extra / Incorrect Keys or Values:** None inside the payload. DPO's `486`-character output is an exact character-for-character prefix of SFT V1's `487`-character output (`sft_output.startswith(dpo_output) == True`). Tool name (`calculate_optimal_routes`), both `orders` entries (`O123`, `O124`), both `vehicles` entries (`V001`, `V002`), and both `constraints` fields (`max_distance: 1000`, `max_delivery_time: "8 hours"`) are completely intact and accurate.
- **Root Cause of Failure:** Only the final root closing brace `}` is missing (`}}` closes `constraints` and `arguments`, leaving the outer root `{` unclosed). Note that `169` tokens is far below `max_new_tokens=512`, so this was **not** caused by hitting the generation token limit (`error=None`); the model emitted EOS prematurely.
- **Meaning vs. Representation:** Although the intended tool call and all parameter values are semantically identical to ground truth, this is **not a harmless formatting difference**. Because the outer JSON object is unclosed, `json.loads()` raises a parse error (`valid_json=False`, `schema_valid=False`), which breaks strict JSON tool execution pipelines unless repaired externally.

---

## 4. All 250 Examples Compared & Classified

### 4.1 Direct SFT V1 vs. DPO V1 Differences (`3 / 250` rows)

Every single raw-string difference across the 250-example test split is listed below:

| Row | Category | SFT Metrics (VJ / Schema / EM) | DPO Metrics (VJ / Schema / EM) | Exact Difference | Classification | Genuine Regression? |
| :---: | :--- | :---: | :---: | :--- | :--- | :---: |
| **`33`** | `synth_tool_call` | `True` / `True` / `True` (`40` tok) | `True` / `True` / `True` (`41` tok) | SFT: `... "date": "2025-06-01"}}`<br>DPO: `... "date": "2025-06-01"} }` | Formatting-only whitespace (`1` extra space before outer `}`) | **No** (Parsed JSON & EM identical) |
| **`52`** | `refusal` | `True` / `True` / `False` (`22` tok) | `True` / `True` / `False` (`26` tok) | User: `"Draft an email about the upcoming event."`<br>GT: `{"error": "missing_info", "detail": "Recipient email address is required to send an email."}`<br>SFT: `{"error": "missing_info", "detail": "Recipient email address and subject line are required."}`<br>DPO: `{"error": "missing_info", "detail": "Recipient email address and subject line are required to draft an email."}` | Refusal wording variation (`+4` tokens; both correctly detect refusal & missing fields) | **No** (Semantically equivalent refusal) |
| **`206`** | `hf_hermes` | `True` / `True` / `True` (`170` tok) | **`False`** / **`False`** / **`False`** (`169` tok) | Missing final root closing brace `}` (`}}` vs. `}}}`) | JSON syntax / premature EOS (`Valid JSON` & `Schema` & `EM` failure) | **Yes** (Genuine structural regression) |

The remaining **`247 / 250` rows (`98.8%`)** had **byte-identical raw outputs** between `HF SFT V1` and `HF DPO V1` (`238` both `exact_match=True`, `9` both `exact_match=False`).

### 4.2 Classification Across All Failure / Difference Axes (`250` Examples)

| Dimension | SFT V1 | DPO V1 | SFT -> DPO Delta | Notes / Affected Row IDs |
| :--- | :---: | :---: | :---: | :--- |
| **JSON Validity** | `250/250` (`100.0%`) | `249/250` (`99.6%`) | `-1` (`-0.4%`) | Regressed solely on Row `206` (`}` omitted). |
| **Exact-Match Correctness** | `240/250` (`96.0%`) | `239/250` (`95.6%`) | `-1` (`-0.4%`) | `0` improved, `1` regressed (Row `206`). `10` shared non-EM rows (`[2, 8, 13, 52, 63, 106, 118, 137, 160, 213]`). |
| **Tool Selection** | `153/153` (`100.0%`) | `153/153` (`100.0%` intended) | `0` | On Row `206`, `"name": "calculate_optimal_routes"` is still emitted, though unparseable as raw JSON. |
| **Tool Arguments (HF Hermes)** | `45/45` valid schema | `44/45` valid schema | `-1` schema fail | `6` shared pre-existing `hf_hermes` non-EM rows (`2, 8, 13, 63, 118, 137`) unchanged; Row `206` arguments are accurate internally but unclosed at root. |
| **Grounded Extraction (`synth_json_extract`)** | `64/64` (`100.0%`) | `64/64` (`100.0%`) | `0` | `64/64` raw-identical and exact-match. |
| **Missing Information / Completeness** | `33/33` refusal TP | `33/33` refusal TP | `0` | No omitted required tool parameters on any parseable prediction; `0` false-negative refusals. |
| **Refusal Correctness** | `33/33` TP (`100%` F1) | `33/33` TP (`100%` F1) | `0` | `29/33` EM identical; `3` non-EM identical (`106, 160, 213`); Row `52` equivalent wording polish (`"... to draft an email."`). `0` FP/FN refusals. |
| **Hallucinated / Unsupported Values** | `1` shared (`Row 2`) | `1` shared (`Row 2`) | `0` | On `Row 2` (`hf_hermes`, Trello template integration), both SFT and DPO filled concrete placeholder example values (`"Login Functionality Bug"`, `"Jane Doe"`) instead of GT's `"Template for ..."` strings — unchanged by DPO. |
| **Formatting-Only Differences** | — | — | `1` (`Row 33`) | `Row 33`: trailing `} }` vs `}}` (parsed JSON identical). Also note shared `Row 13` where both SFT & DPO omitted 1 inner space inside an escaped JSON string (`}]}"` vs `} ]}"`). |

### 4.3 Summary of Shared Non-EM Rows (`10` rows unchanged in behavior by DPO)
For completeness, DPO left all `10` of SFT V1's existing non-exact-match rows semantically unchanged:
- **`hf_hermes` (`6` rows — all Valid JSON and Schema-Valid in both models):**
  - `Row 2`: GT used `"Template for Issue Title"` / `"Template for Reporter Name"`; both models filled concrete dummy values (`"Login Functionality Bug"`, `"Jane Doe"`).
  - `Row 8`: Alternative synthetic file paths (`/path/to/historical_consumption_data.json` vs. `/path/to/historical_energy_consumption.json`).
  - `Row 13`: Escaped JSON string formatting (`...}]}"` vs. `...} ]}"`).
  - `Row 63`: Included all three topics mentioned in the prompt instead of GT's single first topic.
  - `Row 118`: Shorter substring in `page_content` (`"Advanced Web Scraping Techniques"` vs. adding `"automation tools like Selenium and Puppeteer"`).
  - `Row 137`: Concise paraphrase in free-text `content` argument.
- **`refusal` (`4` rows — all `{"error": "missing_info", ...}` Valid JSON and counted as True Positive refusals):**
  - `Rows 52, 106, 160, 213`: Free-text refusal `detail` sentence differs from GT wording while naming missing fields cleanly (only `Row 52` shifted text between SFT and DPO, adding `"to draft an email"`).

---

## 5. Category-Wise Comparison (`HF SFT V1` vs. `HF DPO V1`)

| Category | Rows | Identical Raw Strings | Valid JSON (SFT -> DPO) | Schema Valid (SFT -> DPO) | Exact Match (SFT -> DPO) | Avg Tokens (SFT -> DPO) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `hf_hermes` | `45` | `44 / 45` | `100.00%` -> **`97.78%`** (`-2.22%`) | `100.00%` -> **`97.78%`** (`-2.22%`) | `86.67%` -> **`84.44%`** (`-2.23%`) | `59.11` -> `59.09` |
| `refusal` | `33` | `32 / 33` | `100.00%` -> `100.00%` (`0.00%`) | — (`100%` Refusal F1) | `87.88%` -> `87.88%` (`0.00%`) | `25.09` -> `25.21` |
| `synth_json_extract` | `64` | `64 / 64` | `100.00%` -> `100.00%` (`0.00%`) | — | `100.00%` -> `100.00%` (`0.00%`) | `44.25` -> `44.25` |
| `synth_tool_call` | `108` | `107 / 108` | `100.00%` -> `100.00%` (`0.00%`) | `100.00%` -> `100.00%` (`0.00%`) | `100.00%` -> `100.00%` (`0.00%`) | `48.13` -> `48.14` |
| **Overall** | **`250`** | **`247 / 250`** | **`100.00%` -> `99.60%` (`-0.40%`)** | **`100.00%` -> `99.35%` (`-0.65%` tool)** | **`96.00%` -> `95.60%` (`-0.40%`)** | **`46.07` -> `46.09`** |

- **Latency & Throughput:** Virtually unchanged (`5993.5 ms` / `7.72 tok/s` for SFT V1 vs. `5994.1 ms` / `7.73 tok/s` for DPO V1, `+0.6 ms`).
- **Category-specific observation:** `synth_json_extract`, `synth_tool_call`, and `refusal` showed zero accuracy or schema degradation (`0.00%` delta on all metrics). The only category with any degradation is `hf_hermes` (`-1` row: Row `206`).

---

## 6. Root-Cause Assessment

### Verified Facts
1. **Small policy divergence from SFT V1:** `dpo_v1` was trained with conservative QLoRA DPO hyperparameters (`beta=0.1`, `lr=1e-5`, `1` epoch, `44` optimizer steps on `349` train / `38` eval pairs, per [training_effective_config.json](file:///c:/Users/DEVANSH/Desktop/slm-finetune/experiments/dpo_v1/training_effective_config.json)). Although validation metrics converged cleanly (`eval_loss = 0.190910`, `eval_rewards/accuracies = 1.0`, `eval_rewards/margins = 2.049838`), the resulting weight update remained small (`max_abs_diff = 0.00959594`, `l2_diff = 0.629558`), leaving `247 / 250` greedy test outputs unchanged.
2. **Ceiling effect on SFT V1's strengths:** SFT V1 was already at `100.0%` Valid JSON, `100.0%` Tool Schema Validity, `100.0%` Refusal P/R/F1, and `100.0%` EM on both synthetic tasks (`172/172`). Its only `10` non-EM rows on `test.jsonl` were semantic free-text wording/template differences (`Rows 2, 8, 13, 52, 63, 106, 118, 137, 160, 213`), where SFT was already valid and schema-compliant.
3. **Training-pair mismatch with `Row 206` failure mode:** In [dpo_pairs_train.jsonl](file:///c:/Users/DEVANSH/Desktop/slm-finetune/experiments/dpo_v1/dpo_pairs_train.jsonl), `44 / 349` pairs had `<tools>` (`hf_hermes`) prompts and only `1` pair (`sft_rollout` in `tool_call_correctness`) had an unclosed JSON rejection; `341 / 349` rejections were `curated_contrast` semantic/hallucination errors rather than nested closing-brace calibration negatives.
4. **Depth/length profile of Row `206`:** Only `5` rows in [test.jsonl](file:///c:/Users/DEVANSH/Desktop/slm-finetune/experiments/v1/dataset/test.jsonl) end with `>= 3` consecutive closing braces (`Rows 51, 72, 107, 206, 229`). Among those `5`, `Row 206` is more than twice as long as any other (`487` chars / `170` tokens vs. `117–239` chars) and is the **2nd longest output in the entire 250-row test set** (only `Row 57` at `398` tokens / `951` chars is longer, and it ends cleanly). `169` tokens is well within `max_new_tokens=512`.

### Hypotheses (Inferred, Not Directly Observed via Logits)
- **Hypothesis 1 — Subtle EOS / closing-brace logit calibration drift under BPE brace merging:** Qwen2.5's BPE tokenizer frequently merges brace sequences (`}}`, `}}}`, `} }`). Under a small DPO gradient (`l2_diff = 0.629558`), greedy decoding (`temperature=0.0`) on long nested payloads likely crossed the `<|im_end|>` vs. final `}` decision boundary at step `169` after emitting `}}` (`constraints` + `arguments`), producing an off-by-one brace termination (while Row `33` simultaneously shifted from `}}` to `} }`, supporting subtle brace-token boundary drift).
- **Hypothesis 2 — Why `0` EM improvements occurred:** Because SFT V1 had **no remaining schema, refusal-decision, or synthetic errors** on the frozen test set, Phase 4.9's preference pairs primarily reinforced behaviors SFT V1 already got right on held-out examples (`100%` valid JSON/refusal F1), offering little headroom for exact-match gains on held-out `test.jsonl`.

---

## 7. Final Diagnosis and Recommendation

- **Was there a genuine regression?** **Yes.** Row `206` is a real syntactic/validity failure (`valid_json: True -> False`, `schema_valid: True -> False`) caused by a missing closing `}`, not a harmless formatting discrepancy.
- **Is it isolated or systemic?** **Isolated.** `247 / 250` outputs are byte-identical, `2 / 3` differences (`Row 33` whitespace and `Row 52` refusal wording) preserve validity and task correctness, `4 / 5` deeply nested (`>= 3` closing braces) test rows and the `398`-token `Row 57` test row succeeded cleanly, and all `synth_json_extract` (`64`), `synth_tool_call` (`108`), and `refusal` (`33`) metrics stayed at parity.
- **Did DPO improve qualitative behavior outside exact match?** **No meaningful held-out improvement.** Only `Row 52` added a minor phrase (`"... to draft an email."`), while `Row 2` (placeholder hallucination) and all other `9` shared non-EM rows remained identical.
- **Recommendation:**
  1. **Select `HF SFT V1` (`experiments/sft_v1/adapter`) as the winning candidate** for any downstream evaluation, quantization, or local Ollama/FastAPI serving (`100.0%` Valid JSON, `100.0%` Tool Schema Validity, `100.0%` Refusal F1, `96.0%` Exact Match).
  2. **Retain `DPO V1` (`experiments/dpo_v1/adapter`) strictly as a documented experimental checkpoint**, rather than promoting it over SFT V1.
  3. **If pursuing a future DPO iteration (or serving hardening):** Enforce JSON grammar / constrained decoding (or closing-brace validation at inference time), and reserve DPO preference data for categories where SFT exhibits genuine structural/semantic error rates rather than near-ceiling tasks.
