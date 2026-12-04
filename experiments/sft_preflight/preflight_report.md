# SFT Phase 0 — Dataset Analysis & Training Preflight Report

**Project:** Schema-Align SLM (`Qwen/Qwen2.5-3B-Instruct`, QLoRA SFT)  
**Frozen Dataset:** `experiments/v1/dataset/{train.jsonl, val.jsonl}` (`test.jsonl` excluded from training decisions)  
**Tokenizer / Config Snapshot:** `Qwen/Qwen2.5-3B-Instruct` (`aa8e72537993ba99e69dfaafa59ed015b17504d1`)  
**Target Training Hardware:** Google Colab NVIDIA T4 (16 GB VRAM, Turing SM 7.5)

---

## 1. Dataset Inspection (`train.jsonl` & `val.jsonl`)

| Metric | `train.jsonl` | `val.jsonl` |
| :--- | :---: | :---: |
| **Examples** | 2,000 | 250 |
| **Top-level keys** | `("messages",)` (2,000) | `("messages",)` (250) |
| **Role sequence** | `("system", "user", "assistant")` (2,000) | `("system", "user", "assistant")` (250) |
| **HF Hermes tool calls** | 371 (18.55%) | 51 (20.40%) |
| **Synthetic tool calls** | 812 (40.60%) | 100 (40.00%) |
| **Synthetic JSON extract** | 512 (25.60%) | 62 (24.80%) |
| **Missing-info refusals** | 305 (15.25%, 32 unique details) | 37 (14.80%, 18 unique details) |

### Character Length Summary

| Segment | `train.jsonl` (mean / min / max) | `val.jsonl` (mean / min / max) |
| :--- | :---: | :---: |
| `system` | 602.3 / 280 / 4,522 | 630.9 / 280 / 3,327 |
| `user` | 272.3 / 17 / 3,280 | 300.9 / 18 / 2,374 |
| `system + user` | 874.6 / 297 / 6,645 | 931.8 / 298 / 4,559 |
| `assistant` (overall) | 123.3 / 51 / 2,104 | 122.3 / 50 / 1,016 |
| `assistant` (`hf_hermes`) | 200.9 / — / 2,104 | 193.3 / — / 1,016 |
| `assistant` (`synth_tool_call`) | 121.6 / — / 179 | 120.3 / — / 174 |
| `assistant` (`synth_json_extract`) | 83.4 / — / 97 | 82.8 / — / 98 |
| `assistant` (`refusal`) | 100.3 / — / 118 | 95.7 / — / 115 |

---

## 2. Tokenizer Analysis (`Qwen/Qwen2.5-3B-Instruct`)

Tokenized using the exact `Qwen2Tokenizer` (`tokenizer.json`) and Jinja2 `chat_template` (`tokenizer_config.json`) without truncation (`add_special_tokens=False` after template rendering, matching Hugging Face `apply_chat_template`).

### `train.jsonl` (`n = 2,000`)

| Segment | Min | Mean | Median | P90 | P95 | P99 | Max | > 512 | > 1024 | > 2048 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Complete formatted conversation** | 99 | 264.69 | 147.0 | 755.1 | 929.1 | 1206.2 | 2230 | 337 (16.85%) | 62 (3.10%) | 1 (0.05%) |
| **System + user prompt** *(incl. `<\|im_start\|>assistant\n`)* | 77 | 218.75 | 105.0 | 702.3 | 868.0 | 1104.0 | 1576 | 314 (15.70%) | 32 (1.60%) | 0 (0.00%) |
| **Assistant response (content only)** | 13 | 43.93 | 39.0 | 71.0 | 76.0 | 156.0 | 1100 | 1 (0.05%) | 1 (0.05%) | 0 (0.00%) |
| **Assistant response (incl. `<\|im_end\|>\n`)** | 15 | 45.93 | 41.0 | 73.0 | 78.0 | 158.0 | 1102 | 1 (0.05%) | 1 (0.05%) | 0 (0.00%) |

### `val.jsonl` (`n = 250`)

| Segment | Min | Mean | Median | P90 | P95 | P99 | Max | > 512 | > 1024 | > 2048 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Complete formatted conversation** | 98 | 277.09 | 147.0 | 789.2 | 924.4 | 1135.6 | 1453 | 50 (20.00%) | 5 (2.00%) | 0 (0.00%) |
| **System + user prompt** *(incl. `<\|im_start\|>assistant\n`)* | 78 | 231.31 | 105.0 | 756.2 | 865.5 | 1049.0 | 1106 | 44 (17.60%) | 5 (2.00%) | 0 (0.00%) |
| **Assistant response (content only)** | 16 | 43.78 | 39.0 | 71.0 | 76.0 | 133.1 | 366 | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| **Assistant response (incl. `<\|im_end\|>\n`)** | 18 | 45.78 | 41.0 | 73.0 | 78.0 | 135.1 | 368 | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |

Additional tail checks: `> 1280` is 13/2000 (0.65%) in train and 1/250 (0.40%) in val; `> 1536` is 3/2000 (0.15%) in train and 0/250 (0.00%) in val. Every row exceeding 1,024 tokens is an `hf_hermes` example with a multi-function `<tools>` schema in the system prompt.

### Recommended `max_seq_length`
- **`max_seq_length = 2048`** (recommended), with a **filter dropping or flagging any truncated row** (only 1 training row at 2,230 tokens exceeds 2,048; 0 val rows exceed 1,453).
  - `512` truncates 16.85% of train and 20.00% of val (unacceptable).
  - `1024` truncates 3.10% of train (62 rows) and 2.00% of val (5 rows), cutting off the assistant JSON tail and teaching incomplete JSON.
  - Because `train` mean length is 264.69 tokens and dynamic batch padding pads only to the batch max (with `batch_size=1`), setting `max_seq_length=2048` costs virtually zero extra compute on 97% of examples while preserving 99.95% of train and 100% of val intact.

---

## 3. Chat Template & Loss Masking Inspection

### Template Structure (`tokenizer_config.json`)
- **Format:** ChatML (`<|im_start|>{role}\n{content}<|im_end|>\n`).
- **Special tokens:**
  - `eos_token`: `<|im_end|>` (ID `151645`, `special=True`)
  - `pad_token`: `<|endoftext|>` (ID `151643`, `special=True`) — **distinct from `eos_token`**; do not overwrite `pad_token = eos_token`, otherwise `<|im_end|>` loss is masked out.
  - `bos_token`: `None` (`add_bos_token=False`)
  - Turn opener: `<|im_start|>` (ID `151644`, `special=True`)
  - `<tool_call>` (`151657`) and `</tool_call>` (`151658`) are in vocab (`special=False`).
- **Native `{% generation %}` tags:** **Absent.** The stock `Qwen/Qwen2.5-3B-Instruct` `chat_template` does **not** include `{% generation %}` / `{% endgeneration %}` Jinja tags.
- **TRL `assistant_only_loss=True` behavior:**
  - `DataCollatorForCompletionOnlyLM` has been deprecated and removed in modern TRL (`v1.x`).
  - Passing conversational `"messages"` with `assistant_only_loss=True` works only if the installed TRL version successfully auto-patches the Qwen2.5 template at runtime (`qwen2_5_training.jinja`); otherwise it fails when `return_assistant_tokens_mask=True` finds no `{% generation %}` markers.

### Verified Loss-Masking Recommendation
- **Boundary check across all 2,250 rows (`train` + `val`):**
  - String prefix match (`full_txt.startswith(prompt_txt)`): **2,250 / 2,250 (0 mismatches)**
  - BPE token boundary invariance (`encode(full_txt) == encode(prompt_txt) + encode(completion_txt)`): **2,250 / 2,250 (0 mismatches)**
- **Recommended approach:** Pre-format each row into explicit `{"prompt": ..., "completion": ...}` strings using `tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)` and `messages[-1]["content"] + tokenizer.eos_token + "\n"`, then train with **TRL `SFTConfig(completion_only_loss=True)`** (no `formatting_func`) or an explicit label mask (`labels = [-100] * len(prompt_ids) + completion_ids`). This avoids Jinja `{% generation %}` patching fragility, guarantees `eos_token` (`<|im_end|>`) is included in the loss, and preserves the exact system + user prompt as context.

---

## 4. LoRA Target Module Inspection (`Qwen2ForCausalLM`)

From `Qwen/Qwen2.5-3B-Instruct/config.json`:
- `num_hidden_layers`: `36`
- `hidden_size`: `2048`
- `intermediate_size`: `11008`
- `num_attention_heads`: `16` (`head_dim = 128`)
- `num_key_value_heads`: `2` (GQA 8:1, `kv_dim = 256`)
- `tie_word_embeddings`: `true`
- `vocab_size`: `151936`

Linear projection modules per decoder layer (× 36 layers):
- **Attention (`self_attn`):** `q_proj` (`2048→2048`), `k_proj` (`2048→256`), `v_proj` (`2048→256`), `o_proj` (`2048→2048`)
- **MLP (`mlp`, SwiGLU):** `gate_proj` (`2048→11008`), `up_proj` (`2048→11008`), `down_proj` (`11008→2048`)
- *(Do not target `lm_head` or `embed_tokens` since weights are tied and no new tokens are added.)*

### Trainable Parameter Trade-off (`r=16`)
- **Attention-only (`q_proj, k_proj, v_proj, o_proj`):** `7,372,800` params (**0.24%** of 3.09B). Low capacity because GQA shrinks `k_proj`/`v_proj` to `256` output dims.
- **All-linear (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`):** `29,933,568` params (**0.97%** of 3.09B). Recommended for SFT schema alignment and refusal calibration; fits comfortably in T4 16 GB VRAM.

---

## 5. T4 Compatibility Review (16 GB VRAM, Turing SM 7.5)

| Setting | Status on T4 | Notes / Mitigations |
| :--- | :---: | :--- |
| **4-bit NF4 (`load_in_4bit=True, bnb_4bit_quant_type="nf4"`)** | Compatible | Reduces 3.09B weights to ~2.1 GB VRAM. |
| **FP16 compute (`bnb_4bit_compute_dtype=torch.float16`, `fp16=True`)** | Compatible (Required) | T4 lacks native `bf16`; set `bf16=False`, `torch_dtype=torch.float16`, and use `prepare_model_for_kbit_training()` so norms/trainable params run stably with `GradScaler`. |
| **Double quantization (`bnb_4bit_use_double_quant=True`)** | Compatible | Saves ~0.4 bits/param (~150 MB). |
| **Gradient checkpointing** | Compatible | Mandatory for `max_seq_length=2048`; pass `gradient_checkpointing_kwargs={"use_reentrant": False}` to prevent LoRA hook / accumulation errors. |
| **Batch size 1 + Grad accum 8** | Compatible | Effective batch size = `8` (`250` optimizer steps/epoch over 2,000 rows). Low peak activation memory. |
| **Paged AdamW 8-bit (`optim="paged_adamw_8bit"`)** | Compatible | Prevents optimizer-state OOM spikes on long HF Hermes sequences. |
| **Attention kernel** | Action Needed | Do **not** use `flash_attention_2` (requires Ampere SM 8.0+); use `attn_implementation="sdpa"` or `"eager"`. |

---

## 6. Recommended SFT Configuration & Readiness

- **Dataset & Preprocessing:** Use `experiments/v1/dataset/train.jsonl` and `val.jsonl` formatted as `prompt` + `completion` with `max_seq_length=2048` (dropping or expanding for the single 2,230-token train row so no JSON output is truncated). Preserve `pad_token = "<|endoftext|>"` (`151643`) and `eos_token = "<|im_end|>"` (`151645`).
- **LoRA Config:** `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `bias="none"`, `task_type="CAUSAL_LM"`, `target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]`.
- **Training Hyperparameters:** `per_device_train_batch_size=1`, `gradient_accumulation_steps=8`, `learning_rate=2e-4`, `lr_scheduler_type="cosine"`, `warmup_ratio=0.05`, `num_train_epochs=2` (or `2–3` with `eval_strategy="epoch"`/`steps` and `load_best_model_at_end=True`), `max_grad_norm=0.3`, `fp16=True`, `bf16=False`, `optim="paged_adamw_8bit"`, `gradient_checkpointing=True`, `gradient_checkpointing_kwargs={"use_reentrant": False}`, `completion_only_loss=True`, `seed=42`.
- **Package Compatibility (Colab T4):**
  - Pin coherent Colab T4 CUDA 12.x builds: `torch>=2.4`, `transformers>=4.46,<5.0` (or matching `trl`), `trl>=0.16` (supporting `completion_only_loss=True` in `SFTConfig`), `peft>=0.13`, `bitsandbytes>=0.44`, `accelerate>=1.0`, `datasets>=2.20`. Verify `import bitsandbytes` and `SFTConfig(..., completion_only_loss=True)` in the Colab runtime cell before training.
- **Readiness Verdict:** **READY** to implement the SFT training script/notebook.
