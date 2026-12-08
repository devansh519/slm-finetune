# Phase 4.5 Report — DPO Dataset Generator Fixes & Rebuild

**Project:** Schema-Align SLM (`Qwen/Qwen2.5-3B-Instruct`, QLoRA SFT -> DPO)  
**Target Artifact Directory:** `experiments/dpo_v1/`  
**Source Dataset:** `experiments/v1/dataset/train.jsonl` (`sha256: 113b191aa9db7a9a9258fdb596735af68d6da45f88759c1469b0765410cb2528`, 2,000 rows)  
**Rebuild Timestamp (UTC):** `2026-12-05T13:45:03.214631+00:00`

---

## 1. Executive Summary

All three implementation issues identified in the Phase 4.4 quality audit ([dpo_quality_audit.md](file:///C:/Users/DEVANSH/Desktop/slm-finetune/experiments/dpo_v1/dpo_quality_audit.md)) have been fixed in [prepare_dpo_data.py](file:///C:/Users/DEVANSH/Desktop/slm-finetune/scripts/prepare_dpo_data.py), regression-tested in [test_dpo_preprocessing.py](file:///C:/Users/DEVANSH/Desktop/slm-finetune/tests/test_dpo_preprocessing.py), and verified on the regenerated preference dataset ([dpo_pairs_train.jsonl](file:///C:/Users/DEVANSH/Desktop/slm-finetune/experiments/dpo_v1/dpo_pairs_train.jsonl), [dpo_pairs_eval.jsonl](file:///C:/Users/DEVANSH/Desktop/slm-finetune/experiments/dpo_v1/dpo_pairs_eval.jsonl), [dpo_pairs_manifest.json](file:///C:/Users/DEVANSH/Desktop/slm-finetune/experiments/dpo_v1/dpo_pairs_manifest.json)):

- **Zero non-filepath `/path/to/` bugs remain** across all 380 preference pairs (down from 4/12 sampled FAILs and 22 HF `/path/to/` perturbations in Phase 4.4).
- **Zero false-positive refusal rejections remain**: `rejected_invalid_candidates` dropped from `1` (Row `1666`) to `0`, and `validate_refusal_required_fields()` passes across all `305` `missing_info` refusal rows in `experiments/v1/dataset/train.jsonl`.
- **Safe artifact generation and Colab rollout UX**: `--overwrite` protection prevents accidental overwrites in both `save_dpo_artifacts()` and `generate_sft_rollouts()`, `--categories` allows targeted category rollouts, progress is logged every 25 rows with elapsed time, and `prompt_fingerprint` / `source_category` are recorded on every rollout row.
- **Frozen V1 integrity preserved**: all `13/13` SHA-256 checksums in [checksums.sha256](file:///C:/Users/DEVANSH/Desktop/slm-finetune/experiments/v1/checksums.sha256) match cleanly, `val.jsonl` / `test.jsonl` were never read or modified, and DPO training has not been started.

---

## 2. Exact Code Changes

### 2.1 Grounded Extraction Contrast Fix (`scripts/prepare_dpo_data.py`)
- Added `_NON_FILEPATH_KEYS`, `_FILEPATH_EXTENSIONS_RE`, `_FILEPATH_KEY_TOKENS`, `_split_identifier_tokens(name)`, `is_filepath_argument(arg_name, arg_value)`, and `_EXTRA_UNGROUNDED_ARGS` (`assumed_context`, `auto_populated`, `inferred_source`, `fallback_mode`).
- Updated `_make_contrast_grounded_extraction()`:
  - `/path/to/<key>.json` filepath perturbations are now restricted strictly to arguments where `is_filepath_argument(key, value)` is `True` (explicit path prefixes `/`, `./`, `../`, `\`, known file/data extensions such as `.json`, `.csv`, `.txt`, `.java`, or filepath key tokens without conflicting identifier suffixes such as `_id`, `_name`, `_language`, `_level`, `_hostname`, `_scene`, `_type`, `_token`, `_url`).
  - Non-path string arguments (e.g., `model_id`, `room_name`, `board_name`, `source_language`, `target_language`, `user_id`, `order_id`, `hostname`, `detail_level`) receive an unsupported extra argument from `_EXTRA_UNGROUNDED_ARGS` instead of a synthetic `/path/to/<key>.json` overwrite.

### 2.2 Refusal Validator False-Positive Fix (`scripts/prepare_dpo_data.py`)
- Updated `validate_refusal_required_fields()` ([prepare_dpo_data.py](file:///C:/Users/DEVANSH/Desktop/slm-finetune/scripts/prepare_dpo_data.py#L282-L289)):
  - Narrowed the overly broad `"client"` trigger to `"message to the client"` in the email recipient/subject/body branches so prompts containing `"client presentation"` (e.g., Row `1666`: calendar invite without recipient email; Row `521`: email scheduling without subject/body requirement) no longer trigger false missing-subject or missing-body errors.

### 2.3 Rollout Pipeline & Overwrite Safety (`scripts/prepare_dpo_data.py`)
- Added `classify_source_row()` and `filter_rows_by_categories()` plus `--categories` CLI support.
- Added `--overwrite` CLI flag and `overwrite: bool = False` enforcement in `save_dpo_artifacts()` and `generate_sft_rollouts()`, raising `FileExistsError` when target outputs already exist unless `--overwrite` is explicitly passed.
- Added rollout progress logging every `25` rows (with completion percentage and elapsed seconds) and explicit `source_category` + `prompt_fingerprint` metadata fields on generated rollout JSONL rows.
- Moved `peft` and `transformers` imports inside `generate_sft_rollouts()` after path-isolation, train checksum verification, overwrite check, and CUDA availability checks so CPU-side CLI validation and overwrite checks run cleanly without GPU dependencies.

### 2.4 Regression Tests Added (`tests/test_dpo_preprocessing.py`)
Added three tests verifying every fix:
1. `test_grounded_extraction_only_perturbs_real_filepaths`
2. `test_refusal_validator_client_presentation_regression_and_full_train_sweep`
3. `test_overwrite_protection_and_category_filtering`

---

## 3. Before vs. After Dataset Comparison

Dataset rebuilt via:
```bash
python scripts/prepare_dpo_data.py --local-files-only --overwrite
```

| Metric | Phase 4.4 (Pre-Fix) | Phase 4.5 (Post-Fix) | Delta / Notes |
| --- | ---: | ---: | --- |
| Source train rows read | 2,000 | 2,000 | Unchanged (train-only) |
| Manual-review flagged excluded (Hermes) | 114 | 114 | Preserved (no auto-recovery) |
| Rejected invalid candidates | 1 | **0** | Row `1666` false positive resolved |
| Accepted DPO pairs total | 380 | 380 | Matches target cap |
| `dpo_pairs_train.jsonl` rows | 342 | 342 | 90% split (seed 42) |
| `dpo_pairs_eval.jsonl` rows | 38 | 38 | 10% split (seed 42) |
| Category: `complete_refusal` | 110 | 110 | Exact parity |
| Category: `contextual_clues` | 90 | 90 | Exact parity |
| Category: `grounded_extraction` | 90 | 90 | Exact parity |
| Category: `tool_call_correctness` | 90 | 90 | Exact parity |
| Rejection source: `curated_contrast` | 380 | 380 | Deterministic fallback pairs |
| HF `grounded_extraction` `/path/to/` pairs | 22 | **9** | 7 genuine filepath perturbations + 2 pre-existing `/path/to/` chosen rows with extra-arg rejections |
| Non-path `/path/to/` contrast bugs | 15+ keys (4/12 sampled FAIL) | **0** | Verified programmatically across all pairs |

### Updated Artifact Checksums (`experiments/dpo_v1/dpo_pairs_manifest.json`)
- `dpo_pairs_train.jsonl`: `973029dc0dcdf0119bb794447aadcc312b44f4b97af036bc9f43224bf6c3cebf`
- `dpo_pairs_eval.jsonl`: `5d111848f1472df5f66c6ad1480b20a0d0ac0866af751048d9decd810ab931dc`

---

## 4. Refusal Validator Sweep Results

- Targeted regression checks on `"Email the client presentation to the team"` and Row `1666` (`At least one recipient email address is required.`) pass `(True, "ok")`.
- Full sweep of all `305` `missing_info` refusal rows in `experiments/v1/dataset/train.jsonl` passes with `0` validation errors.
- Confirmed Row `1666` is now accepted cleanly in `experiments/dpo_v1` (`rejected_invalid_candidates: 0`).

---

## 5. Schema Validation, Split Isolation & Token Statistics

From [dpo_pairs_manifest.json](file:///C:/Users/DEVANSH/Desktop/slm-finetune/experiments/dpo_v1/dpo_pairs_manifest.json):
- `all_accepted_schema_validated`: `true` (`100.0%` pass rate across all `380` pairs)
- `prompt_overlap_verified_zero`: `true` (`0` overlapping source fingerprints and `0` overlapping serialized prompts between train `342` and eval `38`)
- `any needs_manual_review in exported pairs`: `false`
- `all source_split == "train"`: `true`
- **Token length bounds** (configured limits: `max_prompt_length_limit = 1600`, `max_completion_length_limit = 704`, `max_length_limit = 2304`):
  - `prompt_tokens`: min `77`, mean `176.23`, p95 `823.3`, max `1306`
  - `chosen_tokens`: min `17`, mean `41.49`, p95 `77.0`, max `232`
  - `rejected_tokens`: min `13`, mean `40.16`, p95 `70.0`, max `205`
  - `max_pair_total_tokens`: min `98`, mean `221.98`, p95 `885.0`, max `1387`

All `380` pairs fit comfortably within the planned Colab T4 sequence bounds (`1387` max total tokens <= `2304`).

---

## 6. Post-Fix Quality Audit Spot-Check

Programmatic + manual stratified inspection across the rebuilt pairs verified:
- **`grounded_extraction` non-path examples (previously failing in Phase 4.4):**
  - Row `828` (`load_ner_model`, arg `model_id`): rejected now adds `"assumed_context": "default"` instead of overwriting `model_id` with `/path/to/model_id.json`.
  - Row `1882` (`create_virtual_game_room`, arg `room_name`): rejected adds `"fallback_mode": "auto"` instead of `/path/to/room_name.json`.
  - Row `1161` (`configure_firewall`, arg `apply_to`): rejected adds `"fallback_mode": "auto"`.
  - Row `355` (`translate_text`, arg `source_language`): rejected adds `"inferred_source": "system_default"` instead of `/path/to/source_language.json`.
- **`grounded_extraction` genuine filepath examples (preserved):**
  - Row `277` (`extract_traffic_features`, `packet_data`: `"network_traffic_data.json"` -> `"/path/to/packet_data.json"`)
  - Row `1208` (`count_specific_requests`, `interaction_data`: `"voice_assistant_interaction_logs.csv"` -> `"/path/to/interaction_data.json"`)
  - Row `796` (`identify_frequently_purchased_medications`, `sales_data`: `"Q1_2023_Pharmacy_Sales.csv"` -> `"/path/to/sales_data.json"`)
  - Row `1524` (`predict_equipment_failures`, `sensor_data`: `"/data/sensor_data_2022.json"` -> `"/path/to/sensor_data.json"`)
  - Row `1685` (`compile_java_file`, `file_path`: `"start/HelloWorldSwing.java"` -> `"/path/to/file_path.json"`)
  - Row `1967` (`annotate_recipes`, `recipes_text_path`: `"recipes_collection.txt"` -> `"/path/to/recipes_text_path.json"`)
  - Row `197` (`predict_peak_demand`, `historical_load_data`: `"historical_load_data.json"` -> `"/path/to/historical_load_data.json"`)
- **`complete_refusal`:** Spot-checked rows `292`, `1599`, `528`, `831`, `1666` — chosen gives specific missing fields; rejected gives generic `"More information is required."` or fabricates tool calls.
- **`contextual_clues`:** Spot-checked rows `611`, `214`, `1369`, `1641` — chosen retains `seat_class`, `location`, `unit`; rejected drops them.
- **`tool_call_correctness`:** Spot-checked rows `362`, `1833`, `1375`, `1476` — chosen satisfies temporal ordering (`end_time > start_time`) and required parameters (`query`, `date`, `body`); rejected violates them.

---

## 7. Verification Summary

- `python -m pytest -v`: **`28 passed`** (`10` in `tests/test_dpo_preprocessing.py`, `6` in `tests/test_eval_hf.py`, `5` in `tests/test_prepare_data.py`, `7` in `tests/test_sft_preprocessing.py`).
- Overwrite protection CLI check (`python scripts/prepare_dpo_data.py --local-files-only` without `--overwrite`): failed cleanly with exit code `1` (`FileExistsError`), preventing accidental overwrite.
- Frozen V1 checksum verification (`experiments/v1/checksums.sha256`): **`13/13` verified, `0` mismatches**.

---

## 8. Files Modified / Created

- Modified: [scripts/prepare_dpo_data.py](file:///C:/Users/DEVANSH/Desktop/slm-finetune/scripts/prepare_dpo_data.py)
- Modified: [tests/test_dpo_preprocessing.py](file:///C:/Users/DEVANSH/Desktop/slm-finetune/tests/test_dpo_preprocessing.py)
- Regenerated: [experiments/dpo_v1/dpo_pairs_train.jsonl](file:///C:/Users/DEVANSH/Desktop/slm-finetune/experiments/dpo_v1/dpo_pairs_train.jsonl)
- Regenerated: [experiments/dpo_v1/dpo_pairs_eval.jsonl](file:///C:/Users/DEVANSH/Desktop/slm-finetune/experiments/dpo_v1/dpo_pairs_eval.jsonl)
- Regenerated: [experiments/dpo_v1/dpo_pairs_manifest.json](file:///C:/Users/DEVANSH/Desktop/slm-finetune/experiments/dpo_v1/dpo_pairs_manifest.json)
- Created: [experiments/dpo_v1/dpo_phase_4_5_report.md](file:///C:/Users/DEVANSH/Desktop/slm-finetune/experiments/dpo_v1/dpo_phase_4_5_report.md)
