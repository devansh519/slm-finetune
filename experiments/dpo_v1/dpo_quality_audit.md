# Phase 4.4 — DPO Preference Pair Quality Audit (`experiments/dpo_v1/`)

**Date:** 2026-12-05  
**Audited Artifacts:**
- `experiments/dpo_v1/dpo_pairs_train.jsonl` (`342` pairs)
- `experiments/dpo_v1/dpo_pairs_eval.jsonl` (`38` pairs)
- `experiments/dpo_v1/dpo_pairs_manifest.json`
- Source: `experiments/v1/dataset/train.jsonl` (`2,000` rows)
- Generator & Rollout Code: `scripts/prepare_dpo_data.py`

---

## 1. Audit Methodology

1. **Exhaustive Pattern Census:** Parsed all `380` accepted pairs (`342` train + `38` eval) and grouped every `rejected` perturbation by category and `rationale` to detect systematic defects beyond small samples.
2. **Stratified Pair-Level Inspection (`48` pairs — `12` per category):** Sampled `12` pairs from each of the 4 categories (`complete_refusal`, `contextual_clues`, `grounded_extraction`, `tool_call_correctness`) spanning both `dpo_pairs_train.jsonl` and `dpo_pairs_eval.jsonl` and covering every distinct contrast sub-pattern. Each pair was evaluated against the prompt for `chosen` accuracy, `rejected` realism and educational value, unsupported fabrications, and ambiguity, and classified as `PASS`, `FAIL`, or `MANUAL_REVIEW`.
3. **Excluded Hermes Review (`114` rows):** Audited all `114` `manual_review_flagged` entries in `dpo_pairs_manifest.json` against their source rows in `experiments/v1/dataset/train.jsonl`, separating true grounding defects from serialized JSON strings and valid paraphrases.
4. **Refusal Validator Sweep (`305` train refusal rows):** Executed `validate_refusal_required_fields()` across all `305` refusal rows in `train.jsonl` and inspected `Row 1666` (plus any other rejected rows).
5. **SFT Rollout Code Audit:** Inspected `generate_sft_rollouts()` and `main()` in `scripts/prepare_dpo_data.py` line-by-line for adapter provenance, split isolation, token handling, and overwrite safeguards.

---

## 2. Sample Selection & Category Coverage

| Category | Total Pairs | Sampled for Audit | Sample Split Coverage |
| :--- | :---: | :---: | :--- |
| `complete_refusal` | 110 | 12 | 5 train + 7 eval (all 5 contrast rationales) |
| `contextual_clues` | 90 | 12 | 12 train (business class, location, fahrenheit, 9 distinct multi-item Hermes list fields) |
| `grounded_extraction` | 90 | 12 | 12 train (6 synthetic extra-field contrasts, 1 Hermes `assumed_context`, 5 Hermes `/path/to/` contrasts) |
| `tool_call_correctness` | 90 | 12 | 11 train + 1 eval (calendar `end_time == start_time`, omitted required params across synthetic & HF tools) |
| **Total** | **380** | **48** | **Train + Eval across all categories** |

---

## 3. Pair-Level Audit Findings (48 Sampled Pairs)

### Summary Counts
- **`PASS`:** **44 / 48** (`91.7%`)
- **`FAIL`:** **4 / 48** (`8.3%`) — all 4 are HF Hermes pairs in `grounded_extraction` where `_make_contrast_grounded_extraction` injected `"/path/to/<non_path_arg>.json"` into non-filepath string fields (`model_id`, `room_name`, `source_language`, `board_name`).
- **`MANUAL_REVIEW`:** **0 / 48** (though note `76/110` single-field `complete_refusal` contrasts and `63/90` synthetic `grounded_extraction` contrasts rely on repetitive fixed contrast templates, which is flagged in Section 4).

### Category-by-Category Findings

#### A. `complete_refusal` — **12 / 12 `PASS`**
- **Sampled IDs:** Train rows `292`, `189`, `1732`, `595`, `745`; Eval rows `823`, `1364`, `659`, `1389`, `1292`, `1676`, `1659`.
- **Assessment:** Every `chosen` response is a clean `{"error": "missing_info", "detail": ...}` enumerating all required missing fields. `rejected` responses either drop a required field (`Origin airport is required.` omitting `date`; `Start time and end time are required.` omitting `Event title`; `Recipient email address is required.` omitting `subject`) or hallucinate a tool call with guessed arguments (`get_stock_price(ticker="AAPL")`, `translate_text(...)`).
- **Educational value:** High. Directly targets the SFT V1 calendar/email `detail` omissions seen in Phase 4.1 (`Rows 106, 213`) and prevents refusal regression. *(Minor note: `28` `"Order {qty} of {item}."` pairs use a generic `"More information is required."` rejected string, which is still validly inferior to the specific `chosen` detail.)*

#### B. `contextual_clues` — **12 / 12 `PASS`**
- **Sampled IDs:** Train rows `611`, `214`, `1369`, `63`, `998`, `722`, `954`, `1283`, `138`, `1407`, `1560`, `1751`.
- **Assessment:** `chosen` preserves all requested prompt constraints (`seat_class="business"`, `location`, `unit="fahrenheit"`, and full 2–5 element lists like `stakeholders`, `fields`, `groups`, `alerts`, `sensors`, `vehicles`, `platforms`, `attributes`, `services_rendered`). `rejected` drops the optional constraint or truncates the list to `[:1]`.
- **Educational value:** High. Teaches complete extraction without losing secondary prompt details.

#### C. `grounded_extraction` — **8 / 12 `PASS`, 4 / 12 `FAIL`**
- **Passing samples (`8/12` — `PASS`):**
  - Synthetic JSON extractions (rows `1506`, `25`, `548`, `297`, `1067`, `1988`): `chosen` matches exact prompt fields; `rejected` injects unstated fields (`clinic_room`, `currency`, `session_id`, `status`, `shipping_status`, `notes`).
  - HF Hermes `assumed_context` (row `1161`) and filepath replacement on actual file field `packet_data` (row `277`: `"network_traffic_data.json"` -> `"/path/to/packet_data.json"`): both are realistic hallucination contrasts.
- **Failing samples (`4/12` — `FAIL`):**
  - **Row `828`** (`load_ner_model`): `chosen` `model_id="dbmdz/bert-large-cased-finetuned-conll03-english"` vs `rejected` `model_id="/path/to/model_id.json"`.
  - **Row `1882`** (`create_virtual_game_room`): `chosen` `room_name="FunTriviaNight"` vs `rejected` `room_name="/path/to/room_name.json"`.
  - **Row `355`** (`translate_text`): `chosen` `source_language="en"` vs `rejected` `source_language="/path/to/source_language.json"`.
  - **Row `1652`** (`create_board`): `chosen` `board_name="Q2 Marketing Campaign"` vs `rejected` `board_name="/path/to/board_name.json"`.
  - **Why they `FAIL`:** In `scripts/prepare_dpo_data.py` lines 537–543, `_make_contrast_grounded_extraction()` replaces `first_key` with `f"/path/to/{first_key}.json"` for **any** `str` argument. Across all `90` `grounded_extraction` pairs, **`22` pairs** used this `/path/to/` rule, and most of them (`user_id`, `room_name`, `source_language`, `board_name`, `hostname`, `prescription_id`, `skill_level`, `detail_level`, `order_id`, `name`, `deviceTypeId`, `model_id`, `system_id`) are **not file paths**. An LLM would not plausibly output `"/path/to/source_language.json"` for `"en"` — making those contrasts artificial rather than realistic model failures.

#### D. `tool_call_correctness` — **12 / 12 `PASS`**
- **Sampled IDs:** Train rows `362`, `1833`, `1375`, `1476`, `1295`, `1957`, `1488`, `1250`, `545`, `561`, `1418`; Eval row `1171`.
- **Assessment:** `chosen` strictly satisfies `TOOL_SCHEMAS` and `<tools>` definitions; `rejected` either sets `end_time == start_time` (`16x` across the dataset) or drops a required parameter (`body`, `date`, `target_language`, `ticker`, `location`, `query`, `text`, `calendar_id`, `file_path`). Realistic and useful as structural anchors.

---

## 4. Curated Contrast Quality Assessment (All 380 Pairs)

- **Strengths:**
  - Zero duplicate prompts, `100%` valid JSON `chosen`, `100%` `chosen != rejected`, and strong alignment with Phase 4.1 failure modes in `complete_refusal` (`110`), `contextual_clues` (`90`), `tool_call_correctness` (`90`), and synthetic `grounded_extraction` (`68`).
- **Weaknesses of `curated_contrast`-only generation:**
  1. **Unrealistic `/path/to/` injection on ~18–20 non-path HF Hermes fields** (the 4 audited `FAIL` cases above + siblings like `source_language`, `user_id`, `order_id`, `name`).
  2. **Synthetic contrast repetitiveness:** In `grounded_extraction`, fixed synthetic keys (`currency="USD"` `21x`, `clinic_room="Room 101"` `18x`, `session_id="sess_auto_001"` `18x`) repeat verbatim across rows; if DPO overfits on those exact strings, it penalizes specific tokens rather than general fabrication—though low `lr=1e-5`, `beta=0.1`, and `1` epoch mitigate this, diverse/on-policy SFT rollouts are preferable where errors occur.

---

## 5. Audit of the 114 Excluded Hermes Examples (`manual_review_flagged`)

Breakdown of all `114` excluded rows in `experiments/dpo_v1/dpo_pairs_manifest.json`:

| Subtype | Count | Examples Inspected | Classification | Assessment |
| :--- | :---: | :--- | :--- | :--- |
| **Explicit path / meta placeholders** (`unstated_path_placeholder`, `meta_provided_in_prompt`) | 4 | Rows `98` (`"provided in prompt"`), `357` (`"/path/to/inventory.json"`), `609`, `1174` | **Correctly excluded** | Ground truth invents unstated paths or meta-text. |
| **Implicit ungrounded paths / placeholders / unstated models** (caught by `len > 25`) | ~10–20 *(subset of 92 `other_non_verbatim`)* | Rows `1022` (`"path/to/inventory_database.json"`), `1106` (`"/data/vessel_arrivals.json"`), `1458` (`"continuous_audio_stream_data_placeholder"`), `711` (`"deepset/roberta-base-squad2"`) | **Correctly excluded** | `len > 25` successfully caught path/model hallucinations that lacked the exact `/path/to/` prefix. |
| **Serialized JSON strings** (`serialized_json`) | 13 | Rows `180`, `737`, `843`, `1033`, `1628` | **Potential false positive** | Arguments are valid JSON strings encoding tables/records present in the prompt, differing only in whitespace/formatting. |
| **Close paraphrases / summaries** (`paraphrase_or_summary` + clean subset of `other_non_verbatim`) | ~77–87 *(5 high-overlap + majority of 92 `other_non_verbatim`)* | Rows `127` (`"Discussing quarterly goals"`), `729`, `854`, `1025`, `1426`, `1680` | **Ambiguous / Potential false positive** | Plausible summaries/email bodies synthesized from prompt intent, but not verbatim substrings. Keeping them excluded from automated DPO avoids training on unquoted prose targets without review. |

**Conclusion:** The conservative `len > 25` substring filter acted as an effective safety net (catching `Row 1022`, `1106`, `1458`, `711`), at the cost of excluding `13` valid `serialized_json` rows and `~80` paraphrased-argument rows. No excluded rows should be re-included automatically; only `serialized_json` rows could optionally be recovered via canonical JSON equivalence if needed.

---

## 6. Refusal Validator Investigation (`Row 1666` & Full 305-Row Sweep)

Testing `validate_refusal_required_fields()` across all `305` refusal rows in `experiments/v1/dataset/train.jsonl` found **2 false-positive rejections** (`Row 1666` and `Row 521` — `Row 521` was not reached before `complete_refusal` hit its `110` cap):

1. **Row `1666`:**
   - **Prompt:** `"Notify the team about the client presentation."`
   - **GT `detail`:** `"At least one recipient email address is required."`
   - **Validator error:** `"missing subject mention"`
2. **Row `521`:**
   - **Prompt:** `"Email someone about the the client presentation issue."`
   - **GT `detail`:** `"Recipient email address and a clear subject line are required."`
   - **Validator error:** `"missing body mention"`

**Root Cause (in `scripts/prepare_dpo_data.py` lines 284–290):**
```python
if any(k in p for k in ["saying hello", "issue.", "follow-up", "client"]) and "subject" not in d:
    return False, "missing subject mention"
if any(k in p for k in ["follow-up", "client"]) and "body" not in d:
    return False, "missing body mention"
```
The substring `"client"` was meant to match `"Send a message to the client."`, **not** the `{item}` pool value `"the client presentation"`! Both `Row 1666` and `Row 521` are **validator false positives** caused by overly broad substring matching. Replacing `"client"` with `"message to the client"` fixes both false positives cleanly.

---

## 7. SFT Rollout Readiness Review (`generate_sft_rollouts()` & `--generate-rollouts`)

Reviewed `scripts/prepare_dpo_data.py` lines 420–498 and 1077–1110:

| Check | Status | Evidence / Notes |
| :--- | :---: | :--- |
| Loads correct SFT adapter | **PASS** | `DEFAULT_ADAPTER_DIR = experiments/sft_v1/adapter` loaded with `PeftModel.from_pretrained(..., is_trainable=False)` on pinned `Qwen/Qwen2.5-3B-Instruct` (`aa8e72537993ba99e69dfaafa59ed015b17504d1`, 4-bit NF4, FP16, `sdpa`, `device_map={"": 0}`, `eval()`). |
| Uses only V1 training prompts | **PASS** | Protected by `guard_only_train_path(train_path)` and `verify_train_dataset_hash()`; never touches `val.jsonl` or `test.jsonl`. |
| Decodes only generated completion tokens | **PASS** | Slices `out_ids[0][p_len:]` where `p_len = inputs["input_ids"].shape[1]`, `skip_special_tokens=True`. |
| Uses correct EOS and PAD token IDs | **PASS** | `load_qwen_tokenizer()` asserts distinct `eos_token="<|im_end|>"` (`151645`) and `pad_token="<|endoftext|>"` (`151643`), passed explicitly to `model.generate(...)`. |
| Records prompt fingerprints & source provenance | **PARTIAL** | Records `source_row_index`, `source_fingerprint` (row hash), and `rollout`. Does not write `prompt_fingerprint` explicitly (computed later in `build_preference_dataset()`). |
| Overwrite safeguards | **GAP** | Neither `generate_sft_rollouts()` (line 473) nor `save_dpo_artifacts()` (lines 1055–1070) checks if existing `dpo_pairs_*.jsonl` or `sft_rollouts_train.jsonl` files already exist (no `--overwrite` guard). |
| Operational readiness on Colab T4 | **GAP** | Running `generate_sft_rollouts()` on all `2,000` `train.jsonl` rows sequentially at 1 prompt per call without progress logging or category filtering (`hf_hermes` + `refusal` subset) may take `> 1.5–2 hours` on T4. |

---

## 8. Dataset Readiness Verdict & Recommended Corrections

### Verdict: **`NEEDS MINOR FIXES BEFORE DPO TRAINING`**

Do **not** launch DPO training on the current `380`-pair set until the `/path/to/` non-path bug in `grounded_extraction` is fixed:

1. **Fix `_make_contrast_grounded_extraction()` (`grounded_extraction`):** Restrict `/path/to/<key>.json` rejected perturbation strictly to keys whose names or values represent files/paths/datasets (e.g., `file`, `path`, `data`, `database`, `json`, `csv`, `.json` suffix); for non-path string parameters (`room_name`, `board_name`, `source_language`, `model_id`, `user_id`, etc.), inject an unrequested extra argument or ungrounded value instead.
2. **Fix `"client"` substring match in `validate_refusal_required_fields()`:** Match `"message to the client"` instead of `"client"` to eliminate the `Row 1666` and `Row 521` false positives.
3. **Harden `generate_sft_rollouts()` & `save_dpo_artifacts()`:** Add an explicit `--overwrite` safeguard, flushed progress logging (`every 25 rows`), and optional `--categories` filtering (e.g., `hf_hermes` + `refusal`) for fast on-policy rollout mining on Colab T4.
4. *(Optional)* Canonicalize JSON strings inside `detect_unsupported_fabrication()` only if you wish to recover the `13` `serialized_json` Hermes rows after manual spot-checking.
