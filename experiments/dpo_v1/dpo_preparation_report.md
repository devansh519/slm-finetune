# Phase 4.2: DPO Preparation & Technical Design Report (`experiments/dpo_v1/`)

**Project:** Schema-Align SLM — QLoRA SFT + DPO Fine-Tuning for Structured JSON & Tool Calling  
**Date:** 2026-12-05  
**Base Checkpoint:** `Qwen/Qwen2.5-3B-Instruct` (revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`)  
**Starting Policy:** `experiments/sft_v1/adapter/` (`r=16`, `lora_alpha=32`, 7 linear projections, 29,933,568 trainable params)  
**Target Training Hardware:** Google Colab NVIDIA Tesla T4 (14.56 GB usable VRAM, Compute Capability 7.5)  
**Source Data Restriction:** Derived **strictly** from `experiments/v1/dataset/train.jsonl` (`2,000` rows, SHA-256 `113b191aa9db7a9a9258fdb596735af68d6da45f88759c1469b0765410cb2528`). Never uses `val.jsonl`, `test.jsonl`, or `eval/results_sft_v1.json`.

---

## 1. Current Implementation Assessment

### 1.1 Verified Library Stack & Environment
From `experiments/sft_v1/package_versions.json`, `training/requirements-colab.txt`, and `experiments/sft_v1/adapter/adapter_config.json`:

| Component | Colab T4 Runtime (Verified in `sft_v1`) | Local Windows Dev Environment | DPO Notes |
| :--- | :--- | :--- | :--- |
| **Python** | `3.13.16` | `3.14.5` (CPU `torch 2.12.1+cpu`) | Local env validates data/config/tests; DPO runs on Colab T4 |
| **PyTorch** | `2.14.1+cu130` | `2.12.1+cpu` | CUDA required for 4-bit NF4 `bitsandbytes` |
| **Transformers** | `4.57.6` | Not installed | Supports `Qwen2ForCausalLM`, `sdpa`, `BitsAndBytesConfig` |
| **TRL** | `0.29.1` | Not installed | Provides `DPOConfig` and `DPOTrainer` |
| **PEFT** | `0.22.0` | Not installed | Supports multi-adapter `PeftModel` (`load_adapter`) |
| **bitsandbytes** | `0.50.2` | Not installed | 4-bit NF4 + `paged_adamw_8bit` |
| **Accelerate / Datasets** | `1.16.0` / `4.8.5` | `-` / `5.2.0` | `Dataset.from_list` compatible with `DPOTrainer` |

*(Note: `training/requirements-colab.txt` specifies `trl>=0.16.0,<1.0.0`, which resolved to `trl==0.29.1` in Colab. Before running DPO, a Colab preflight check must dynamically inspect `DPOConfig` and `DPOTrainer` signatures via `inspect.signature`, mirroring `inspect_trl_compatibility()` in `training/sft_train.py`.)*

### 1.2 Starting Policy & Reference Model Compatibility
- **Starting Policy (`experiments/sft_v1/adapter/`):** Saved PEFT LoRA adapter (`peft_version: 0.22.0`, `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `bias="none"`, `task_type="CAUSAL_LM"`, `target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]`, `base_model_name_or_path="Qwen/Qwen2.5-3B-Instruct"`).
- **Critical Reference-Model Pitfall:** In DPO, the reference policy $\pi_{\text{ref}}$ must be the **SFT V1 model ($\pi_{\text{SFT}}$)**, **not** the untrained base model ($\pi_{\text{base}}$). If you load a single PEFT adapter onto a quantized base model and pass `ref_model=None` without a second reference adapter, `DPOTrainer` disables the adapter (`disable_adapter()`), accidentally computing KL divergence against the untrained base model (`0.00%` exact match!).

### 1.3 ChatML / Tokenizer & EOS Handling
From `experiments/sft_v1/preprocessing_report.json` and `experiments/sft_v1/adapter/tokenizer_config.json`:
- **EOS token:** `<|im_end|>` (ID `151645`).
- **PAD token:** `<|endoftext|>` (ID `151643`) — distinct from `eos_token`; must **not** be overwritten with `eos_token` during DPO, otherwise `<|im_end|>` gets masked in preference log-probs.
- **Chat template invariant:** Prompts end cleanly with `<|im_start|>assistant\n` (`add_generation_prompt=True`), and completions are `<json_string><|im_end|>\n` with **0/2,000** BPE boundary mismatches in `train.jsonl`.
- **TRL `DPOTrainer` formatting trap:** In `trl==0.29.1`, if `prompt`, `chosen`, and `rejected` are passed as raw strings vs conversational message lists, `DPOTrainer` only skips `apply_chat_template` when inputs are already strings (standard preference format: `{"prompt": str, "chosen": str, "rejected": str}`). We must verify on 1 tokenized batch in Colab that `<|im_start|>system` and `<|im_end|>` appear **exactly once** per turn (no double-templating) and `eos_token_id` (`151645`) terminates both `chosen` and `rejected`.

---

## 2. Proposed DPO Architecture

### 2.1 Dual-Adapter Single-Base Architecture (Recommended for T4 16 GB)
Instead of loading two 4-bit base models (~4.2 GB) or performing a lossy 4-bit `merge_and_unload()`, load the pinned 4-bit NF4 base model **once** and attach `experiments/sft_v1/adapter/` twice as named adapters:

1. **Quantized Base Model (Frozen, 4-bit NF4):**
   - `Qwen/Qwen2.5-3B-Instruct` (rev `aa8e72537993ba99e69dfaafa59ed015b17504d1`), `load_in_4bit=True`, `bnb_4bit_quant_type="nf4"`, `bnb_4bit_use_double_quant=True`, `bnb_4bit_compute_dtype=torch.float16`, `torch_dtype=torch.float16`, `attn_implementation="sdpa"`, `device_map={"": 0}`, `model.config.use_cache = False`.
2. **Active Policy Adapter (`adapter_name="policy"`, trainable):**
   - `model = PeftModel.from_pretrained(base_model, "experiments/sft_v1/adapter", is_trainable=True, adapter_name="policy")`
   - Prepare k-bit training with `gradient_checkpointing_kwargs={"use_reentrant": False}` and verify trainable `"policy"` LoRA params are FP32.
3. **Frozen Reference Adapter (`adapter_name="reference"`, frozen):**
   - `model.load_adapter("experiments/sft_v1/adapter", adapter_name="reference")` (trainable=`False` / frozen by `DPOTrainer`).
4. **TRL Routing:**
   - Pass `ref_model=None` with `DPOConfig(model_adapter_name="policy", ref_adapter_name="reference", precompute_ref_log_probs=True)`.
   - `precompute_ref_log_probs=True` computes $\log \pi_{\text{SFT}}(y_w|x)$ and $\log \pi_{\text{SFT}}(y_l|x)$ once upfront before Step 1, removing the reference forward pass from the training loop and cutting peak activation VRAM roughly in half.

**Fallback Architecture (if `peft==0.22.0` + `prepare_model_for_kbit_training` conflicts with dual adapters):**
Merge `experiments/sft_v1/adapter/` into a temporary FP16 checkpoint on disk (`merge_and_unload()` on an FP16 unquantized base load, never directly on 4-bit weights), reload that merged SFT checkpoint in 4-bit NF4, and attach a fresh trainable LoRA `peft_config` (`r=16`, `lora_alpha=32`, same 7 modules) with `ref_model=None` (so disabling the DPO LoRA recovers $\pi_{\text{SFT}}$).

### 2.2 Safe Artifact & Checkpoint Layout (`experiments/dpo_v1/`)
All outputs will be isolated under a new directory `experiments/dpo_v1/` (never touching `experiments/v1/` or `experiments/sft_v1/`):
- `experiments/dpo_v1/dpo_pairs_train.jsonl` & `dpo_pairs_eval.jsonl` (strictly derived from `train.jsonl`)
- `experiments/dpo_v1/dpo_pairs_manifest.json` (hashes, source row IDs/fingerprints, category counts, validation status)
- `experiments/dpo_v1/effective_config.json` & `package_versions.json`
- `experiments/dpo_v1/checkpoint-*` (intermediate checkpoints)
- `experiments/dpo_v1/adapter/` (final/best DPO PEFT adapter + tokenizer)
- `experiments/dpo_v1/training_logs.json` & `eval_metrics.json`

---

## 3. Preference Dataset Design (Strictly from `train.jsonl`)

### 3.1 Source Pool & Split Isolation
Source file: `experiments/v1/dataset/train.jsonl` (`2,000` rows total: `812` `synth_tool_call`, `512` `synth_json_extract`, `371` `hf_hermes`, `305` `refusal`; `data/processed/train.jsonl` has identical SHA-256 `113b191aa9db7a9a9258fdb596735af68d6da45f88759c1469b0765410cb2528`).
- **Strictly excluded:** `experiments/v1/dataset/val.jsonl`, `experiments/v1/dataset/test.jsonl`, `eval/results_sft_v1.json`, and all test predictions.
- **Recommended dataset size:** **320–420 high-signal preference pairs** (not padded with arbitrary synthetic pairs), split `90/10` (`~360` DPO-train / `~40` DPO-eval) **exclusively within `train.jsonl`-derived pairs** by prompt fingerprint (zero prompt overlap between DPO-train and DPO-eval).

### 3.2 Preference Categories & Construction Strategy

| Category | Target Share | Construction Source (`train.jsonl` only) | `chosen` Construction | `rejected` Construction |
| :--- | :---: | :--- | :--- | :--- |
| **A. Grounded Extraction & Hallucination Avoidance** | ~25% (~90–105 pairs) | `hf_hermes` prompts with hypothetical examples, unstated paths, or prompt-referenced data | Grounded `train.jsonl` JSON matching schema without inventing unstated values | SFT rollout (temperature `0.7`–`0.9` on `train.jsonl`) or controlled perturbation inventing unsupported file paths, error text, or hypothetical example values |
| **B. Complete Missing-Info Refusals** | ~35% (~120–145 pairs) | `refusal` rows in `train.jsonl` (covering flight, email, calendar, search, translate, stock, entity, order) | `{"error": "missing_info", "detail": ...}` explicitly naming **all** missing required fields | Incomplete refusal `detail` omitting required fields (e.g., `"Start time and end time are required"` when `title` / `recurrence_rule` are also missing), or hallucinated tool call attempting to guess missing params |
| **C. Preserve Contextual Clues** | ~20% (~65–85 pairs) | Multi-clause / multi-constraint `hf_hermes` rows in `train.jsonl` | Full schema-compliant extraction retaining all prompt lists, nested objects, and disambiguating clauses | Over-shortened SFT rollout or truncated argument dropping secondary list items, tasks, or disambiguating phrases |
| **D. Tool-Call Correctness** | ~20% (~65–85 pairs) | `synth_tool_call` & `hf_hermes` rows in `train.jsonl` | Exact schema-valid tool call with required args, correct enum/types, and valid temporal/value constraints | Wrong optional/required args (e.g., omitted `seat_class="business"`, wrong enum, extra unrequested wrapper key, or `<tool_call>` XML/markdown fence formatting error from rollout) |

*(Note: Generating natural `rejected` candidates by running the SFT V1 adapter on `train.jsonl` prompts at `temperature=0.7, top_p=0.9` + deterministic schema filtering provides on-policy negative examples, supplemented by targeted contrast negatives where SFT already achieves near-zero error on `train.jsonl`.)*

---

## 4. Sample Preference Pairs (Derived Strictly from `experiments/v1/dataset/train.jsonl`)

All four examples below come verbatim from `experiments/v1/dataset/train.jsonl` (row indices and SHA-256 fingerprints verified; `chosen` validated against each row's JSON schema).

### Sample 1 — Category A: Grounded Extraction & Hallucination Avoidance
- **Source:** `train.jsonl` Row `98` | Fingerprint: `c3bc1092ce5a4f66...` | Tool: `assess_distribution_performance` (`required: ["sales_data", "channel_data"]`)
- **Prompt (`user` turn summary):** Asks to call `assess_distribution_performance` with internal sales markdown table (`Online $500,000 10%`, `Retail $300,000 -5%`, `Wholesale $200,000 2%`) and competitor channels (`social media influencers, subscription boxes, and pop-up stores`), while parts 2–3 list placeholder `[URL to ...]` references.
- **`chosen` (valid JSON, matches `train.jsonl[98]` GT):**
  ```json
  {"name": "assess_distribution_performance", "arguments": {"sales_data": "provided in prompt", "channel_data": "provided in prompt"}}
  ```
- **`rejected` (hallucinated unstated file paths / fabricated URLs):**
  ```json
  {"name": "assess_distribution_performance", "arguments": {"sales_data": "/path/to/internal_sales_data.json", "channel_data": "https://example.com/distribution_channels.json"}}
  ```
- **Rationale:** `chosen` adheres to the grounded prompt reference without inventing `/path/to/...` paths or `example.com` URLs absent from the prompt.
- **Validation:** `chosen` parses as valid JSON, matches `assess_distribution_performance` schema (`required: ["sales_data", "channel_data"]`, types `string`), `PASS`. *(Flagged for manual review during pair curation: check whether prompts containing `[URL to ...]` placeholders should have `identify_potential_channels` / `forecast_distribution_impact` tested as refusals or single-turn `assess_distribution_performance` calls.)*

### Sample 2 — Category B: Complete Missing-Information Refusals
- **Source:** `train.jsonl` Row `1184` | Fingerprint: `057f96fcd2552159...` | Schema: `create_calendar_event` (`required: ["title", "start_time", "end_time"]`)
- **Prompt (`user` turn):** `Schedule a meeting.`
- **`chosen` (valid JSON, matches `train.jsonl[1184]` GT):**
  ```json
  {"error": "missing_info", "detail": "Event title, start time, and end time are required to create a calendar event."}
  ```
- **`rejected` (incomplete `detail` omitting `Event title`):**
  ```json
  {"error": "missing_info", "detail": "Start time and end time are required to create a meeting."}
  ```
- **Rationale:** Both are valid `missing_info` JSON objects, but `"Schedule a meeting."` lacks `title`, `start_time`, and `end_time`. `chosen` enumerates **all** missing required fields, directly countering the SFT failure pattern where `"Start time and end time are required..."` omitted `Event title`.
- **Validation:** `chosen` parses cleanly, keys `{"error", "detail"}`, `error == "missing_info"`, all required missing fields named, `PASS`.

### Sample 3 — Category C: Preserve Contextual Clues
- **Source:** `train.jsonl` Row `12` | Fingerprint: `fb2525c96c533234c6b7ce4a9d43a837f4d9f2afb05233ba4e705bc8cb80a5f0` | Tool: `initialize_workflow_organization` (`required: ["case_id", "milestones", "document_deadlines", "team_members"]`)
- **Prompt (`user` turn summary):** Legal case `"Case-001"` specifying 3 milestones, 2 document deadlines, and 4 team members (`John Doe`, `Jane Smith`, `Richard Roe`, `Emily Davis`) with exact roles and task lists.
- **`chosen` (valid JSON, matches `train.jsonl[12]` GT — preserves all 3 milestones, 2 deadlines, 4 team members & all tasks):**
  ```json
  {"name": "initialize_workflow_organization", "arguments": {"case_id": "Case-001", "milestones": [{"name": "Initial Client Meeting", "due_date": "2023-05-10"}, {"name": "Discovery Phase Completion", "due_date": "2023-06-15"}, {"name": "Pre-trial Motions", "due_date": "2023-08-01"}], "document_deadlines": [{"document_name": "Client Affidavit", "due_date": "2023-05-20"}, {"document_name": "Witness List", "due_date": "2023-07-05"}], "team_members": [{"name": "John Doe", "role": "Lead Attorney", "tasks": ["case strategy", "client communications"]}, {"name": "Jane Smith", "role": "Paralegal", "tasks": ["research", "documentation"]}, {"name": "Richard Roe", "role": "Junior Attorney", "tasks": ["assisting with motions", "legal analysis"]}, {"name": "Emily Davis", "role": "Legal Secretary", "tasks": ["scheduling", "filing"]}]}}
  ```
- **`rejected` (over-shortened / truncated contextual lists & omitted tasks):**
  ```json
  {"name": "initialize_workflow_organization", "arguments": {"case_id": "Case-001", "milestones": [{"name": "Initial Client Meeting", "due_date": "2023-05-10"}], "document_deadlines": [{"document_name": "Client Affidavit", "due_date": "2023-05-20"}], "team_members": [{"name": "John Doe", "role": "Lead Attorney", "tasks": ["case strategy"]}]}}
  ```
- **Rationale:** `chosen` retains every contextual item and task descriptor explicitly given in the prompt; `rejected` drops 2 milestones, 1 deadline, 3 team members, and secondary task strings.
- **Validation:** `chosen` parses cleanly, matches `initialize_workflow_organization` schema and all required arrays/objects, `PASS`.

### Sample 4 — Category D: Tool-Call Correctness
- **Source:** `train.jsonl` Row `5` | Fingerprint: `54a1dc4231f3c446...` | Tool: `generate_basic_auth_header` (`required: ["username", "password"]`)
- **Prompt (`user` turn summary):** Requests Basic Auth header for GET `'https://api.example.com/data'` with username `'user_api'` and password `'pass123'`.
- **`chosen` (valid JSON, matches `train.jsonl[5]` GT):**
  ```json
  {"name": "generate_basic_auth_header", "arguments": {"username": "user_api", "password": "pass123"}}
  ```
- **`rejected` (schema violation: extra unrequested `endpoint` argument + `<tool_call>` wrapper / wrong argument structure):**
  ```json
  {"name": "generate_basic_auth_header", "arguments": {"username": "user_api", "password": "pass123", "endpoint": "https://api.example.com/data"}}
  ```
- **Rationale:** Even though `'https://api.example.com/data'` appears in the prompt, `generate_basic_auth_header` only accepts `username` and `password`. `chosen` strictly obeys the tool schema without injecting unrequested parameters.
- **Validation:** `chosen` parses cleanly, matches `generate_basic_auth_header` schema (`required: ["username", "password"]`, no extra keys), `PASS`.

---

## 5. Preference Pair Quality Safeguards

1. **Demonstrable Separation:** Enforce `chosen != rejected` after JSON canonicalization (`json.dumps(json.loads(...), sort_keys=True)`). Reject any pair where `chosen` and `rejected` only differ in key order or insignificant whitespace.
2. **Mandatory Schema Validation on `chosen`:**
   - Must parse via `json.loads()` without markdown fences or `<tool_call>` tags.
   - Synthetic tool calls checked against `TOOL_SCHEMAS` (valid tool name, all required params present, no unknown params, valid types/enums).
   - Refusal `chosen` outputs checked for exact keys `{"error", "detail"}`, `error == "missing_info"`, and explicit mention of **all** missing required parameters for the implied tool.
   - HF Hermes `chosen` outputs validated against the `<tools>` JSON schema embedded in that row's system prompt.
3. **Zero Unsupported Fabrication in `chosen`:** Automated check verifying `chosen` never introduces `/path/to/` placeholders, URLs, emails, or entity names absent from the source `train.jsonl` prompt unless already present verbatim in `train.jsonl` ground truth (and flag any `train.jsonl` rows that themselves have `/path/to/` or meta-placeholders for manual review before inclusion!).
4. **No Contradictory Preferences:** Enforce prompt-level uniqueness—never include two pairs with the same prompt where a refusal is `chosen` in one and a tool call is `chosen` in the other, or where different `detail` styles contradict each other.
5. **Deduplication:** Deduplicate by `(prompt_fingerprint, chosen_canonical, rejected_canonical)` and enforce 1 pair per unique `train.jsonl` prompt (prevents gradient dominance by repeated prompts).
6. **Full Provenance:** Every pair stores `source_split="train"`, `source_row_index`, `source_fingerprint`, `category`, `rejection_source` (`sft_rollout` vs `curated_contrast`), and `schema_validated=True`.
7. **Distribution & Validation Reporting:** Automatically log per-category pair counts, rejection-source counts, token-length percentiles, and schema pass rates into `experiments/dpo_v1/dpo_pairs_manifest.json`.
8. **Manual Review Flagging:** Any `hf_hermes` training row whose prompt omits required file paths/text yet whose GT uses `/path/to/...`, `"provided in prompt"`, or `"Template for ..."` is automatically flagged `needs_manual_review=True` and excluded from automated pair generation until reviewed.

---

## 6. Recommended DPO Training Design & Hyperparameters (`trl==0.29.1`)

### 6.1 Configuration Table

| Parameter | Recommended Value | Plain-English Purpose |
| :--- | :--- | :--- |
| **`model_adapter_name` / `ref_adapter_name`** | `"policy"` / `"reference"` (`ref_model=None`) | Trains one copy of the SFT V1 LoRA adapter while keeping a second frozen SFT V1 copy as the reference policy on the same 4-bit base model. |
| **`precompute_ref_log_probs`** | `True` | Computes reference model scores once before training starts, eliminating the reference forward pass per step and saving significant VRAM. |
| **`beta`** | `0.1` | Controls how strongly DPO penalizes drifting away from the SFT V1 model. `0.1` keeps SFT's `100%` JSON validity and `96%` exact match intact while adjusting target preferences. |
| **`loss_type`** | `"sigmoid"` | Standard Bradley-Terry DPO objective maximizing the log-odds margin of `chosen` over `rejected`. |
| **`learning_rate`** | `1e-5` (fallback `5e-6`) | 20× smaller than SFT (`2e-4`) so DPO nudges behavior gently without erasing SFT schema knowledge or causing reward-hacking collapse. |
| **`lr_scheduler_type` / `warmup_ratio`** | `"cosine"` / `0.1` | Smoothly ramps up LR over the first 10% of steps, then decays to zero for stable late-training convergence. |
| **`per_device_train_batch_size` / `gradient_accumulation_steps`** | `1` / `8` (effective batch `8`) | Processes 1 pair (`chosen` + `rejected`) per micro-step to fit T4 VRAM while accumulating gradients across 8 pairs per weight update. |
| **`num_train_epochs`** | `1` (max `2` with eval checkpointing) | DPO on ~350–400 curated pairs overfits quickly; 1 epoch (~45–50 optimizer steps) is typically optimal, keeping `eval_strategy="steps"` every 15 steps. |
| **`max_length` / `max_prompt_length` / `max_completion_length`** | `2304` / `1600` / `704` | Matches SFT's `2304` ceiling (`train.jsonl` max prompt = `1,576`) so long `<tools>` prompts and full JSON responses are never truncated. |
| **`fp16` / `bf16`** | `True` / `False` | Matches T4 SM 7.5 hardware (no native `bf16`), matching `bnb_4bit_compute_dtype=torch.float16`. |
| **`optim`** | `"paged_adamw_8bit"` | Offloads optimizer spikes cleanly to CPU RAM if needed, preventing OOM on 2,000+ token sequences. |
| **`gradient_checkpointing`** | `True` (`use_reentrant=False`) | Recomputes activations during backprop rather than storing them in VRAM, essential when `concatenated_forward` runs `chosen` + `rejected` together. |
| **`max_grad_norm` / `seed`** | `0.3` / `42` | Clips outlier DPO gradient spikes and guarantees reproducibility. |
| **Save / Eval Strategy** | `eval_strategy="steps"`, `eval_steps=15`, `save_strategy="steps"`, `save_steps=15`, `load_best_model_at_end=True`, `metric_for_best_model="eval_loss"` | Evaluates DPO loss and reward margin (`rewards/margins`) frequently on the held-out `train.jsonl`-derived DPO eval slice and saves the best adapter without overfitting. |

---

## 7. Memory & Compute Considerations (Colab Tesla T4 — 14.56 GB Usable VRAM)

- **Static VRAM footprint:**
  - 4-bit NF4 `Qwen2.5-3B` base weights: `~2.10 GB`
  - `"policy"` FP32 trainable LoRA (`29.93M` params) + `"reference"` frozen FP16 LoRA: `~0.18 GB`
  - `paged_adamw_8bit` optimizer states + gradients (`policy` only): `~0.18 GB`
  - Total static footprint: **`~2.5 GB`** (leaving `~12.0 GB` for activations and logits).
- **Peak dynamic VRAM risk:**
  - `DPOTrainer` runs `chosen` and `rejected` together (`2 × seq_len` per micro-batch). For the longest `hf_hermes` prompts (`~1,600–2,230` tokens), materializing FP16 logits (`2 × 2230 × 151936 × 2 bytes`) consumes **`~1.35 GB`** just for the output logit tensor, plus intermediate attention activations.
  - Because `precompute_ref_log_probs=True` frees reference forward activations during training and `gradient_checkpointing` (`use_reentrant=False`) recomputes transformer blocks, peak VRAM stays comfortably around **`~5.5–7.5 GB`**, well within T4's `14.56 GB` limit.
- **Runtime estimate:** Precomputing reference log-probs on ~360 pairs takes `~1–2 min`; 1 epoch (`~45` optimizer steps) takes `~6–12 min` on T4.

---

## 8. Risks & Unresolved Questions

1. **TRL `0.29.1` Dual-Adapter + k-bit Gradient Checkpointing Interaction:** Must verify in a Colab smoke test that `PeftModel` with both `"policy"` (`is_trainable=True`) and `"reference"` (`is_trainable=False`) works cleanly with `prepare_model_for_kbit_training` and `DPOConfig(precompute_ref_log_probs=True)` (keep FP16-merge fallback ready).
2. **DPO Regression on Synthetic Exact Match (`100%` -> risk of drift):** Because `synth_tool_call` and `synth_json_extract` already score `100.00%`, DPO preference pairs must include ~20% Category D anchors and monitor `rewards/accuracies` & `eval_loss` closely so `beta=0.1` + `lr=1e-5` does not degrade SFT precision.
3. **Unresolved Data Policy on Underspecified Hermes Prompts (`Row 98` / `Row 8`-style):** Manual review is required to decide whether underspecified `hf_hermes` prompts in `train.jsonl` that use `[URL to ...]` or `"provided in prompt"` should be excluded from DPO or converted into explicit refusals (`missing_info`).
4. **DPO Evaluation Set Sizing:** Because `val.jsonl` and `test.jsonl` are strictly excluded, DPO validation during training relies on a held-out 10% partition of `train.jsonl`-derived pairs (`~35–40` pairs), before final `eval/evaluate_hf.py` evaluation on `test.jsonl`.

---

## 9. Step-by-Step Implementation Plan (Next Phase)

1. **Preflight & Rollout Collection (from `train.jsonl` only):**
   - Inspect `DPOConfig` and `DPOTrainer` signatures in Colab (`trl==0.29.1`).
   - Run SFT V1 on `train.jsonl` prompts (or targeted subsets) to harvest on-policy `rejected` rollouts alongside curated contrast pairs.
2. **Build & Validate Preference Dataset (`scripts/prepare_dpo_data.py`):**
   - Implement schema checks, hallucination/URL checks, deduplication, provenance manifest, and strict `val.jsonl`/`test.jsonl` path guards.
   - Add pytest unit tests (`tests/test_dpo_preprocessing.py`) verifying schema validation, prompt uniqueness, and split isolation.
3. **Implement DPO Training Pipeline (`training/dpo_config.yaml`, `training/dpo_train.py`, `notebooks/02_dpo_training.ipynb`):**
   - Include Colab smoke test (1-step forward/backward loss + VRAM check + dual-adapter log-prob sanity check) gated behind `RUN_FULL_DPO = False`.
4. **Train & Evaluate (`experiments/dpo_v1/`):**
   - Run DPO training on Colab T4, back up adapter/logs to Drive, then run controlled `eval/evaluate_hf.py` comparison across **HF Base vs SFT V1 vs DPO V1** on `experiments/v1/dataset/test.jsonl`.
