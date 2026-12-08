"""
dpo_train.py
============
Reusable QLoRA Direct Preference Optimization (DPO) module for Schema-Align SLM,
aligned with TRL 0.29.1 native PEFT reference-adapter handling.

TRL 0.29.1 workflow:
  1. Load pinned 4-bit NF4 Qwen2.5-3B-Instruct once (FP16 compute, SDPA attention).
  2. Prepare for k-bit training and load `experiments/sft_v1/adapter/` ONCE as the
     trainable `"default"` adapter (`is_trainable=True`).
  3. Instantiate `DPOTrainer(..., model=model, ref_model=None)` and let TRL 0.29.1
     automatically add `"ref"` as a frozen copy of `"default"`.
  4. Immediately restore trainable `"default"` weights to FP32 and frozen `"ref"`
     weights from the pre-trainer SFT V1 snapshot (preventing TRL's internal quantized
     `torch.bfloat16` cast from truncating SFT weights or breaking FP16 GradScaler on T4),
     then verify `"default"`/`"ref"` weights, grad flags, and Step-0 logit parity.
  5. Run a 1-step temp-dir T4 smoke test confirming finite loss, `"default"` updates,
     and `"ref"` immutability before gated full training (`--mode train --confirm-train`).
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.prepare_dpo_data import (  # noqa: E402
    DEFAULT_MAX_COMPLETION_LENGTH,
    DEFAULT_MAX_LENGTH,
    DEFAULT_MAX_PROMPT_LENGTH,
    EXPECTED_EOS_TOKEN_ID,
    EXPECTED_PAD_TOKEN_ID,
    REQUIRED_RECORD_FIELDS,
    guard_only_train_path,
    row_fingerprint,
    text_fingerprint,
    validate_preference_record,
    verify_train_dataset_hash,
)
from scripts.prepare_sft_data import (  # noqa: E402
    encode_no_special,
    load_qwen_tokenizer,
    load_yaml_config,
    sha256_file,
)
from training.sft_train import (  # noqa: E402
    build_bnb_config,
    collect_package_versions,
)

DEFAULT_DPO_CONFIG_PATH = REPO_ROOT / "training" / "dpo_config.yaml"


def validate_dpo_config(cfg: dict[str, Any]) -> None:
    """Validate DPO configuration invariants before loading model or preference pairs."""
    data_cfg = cfg["data"]
    guard_only_train_path(data_cfg["source_train_file"])
    for disallowed_name in ("val.jsonl", "test.jsonl"):
        if Path(data_cfg["train_file"]).name.lower() == disallowed_name:
            raise ValueError(f"Disallowed train_file: {data_cfg['train_file']}")
        if Path(data_cfg["eval_file"]).name.lower() == disallowed_name:
            raise ValueError(f"Disallowed eval_file: {data_cfg['eval_file']}")

    model_cfg = cfg["model"]
    if model_cfg.get("attn_implementation") == "flash_attention_2":
        raise ValueError("flash_attention_2 is unsupported on NVIDIA T4 (SM 7.5); use 'sdpa'.")
    if model_cfg.get("use_cache", True) is not False:
        raise ValueError("model.use_cache must be False during gradient-checkpointed training.")

    quant_cfg = cfg["quantization"]
    if not quant_cfg.get("load_in_4bit"):
        raise ValueError("QLoRA requires quantization.load_in_4bit=True.")
    if quant_cfg.get("bnb_4bit_quant_type") != "nf4":
        raise ValueError("QLoRA requires bnb_4bit_quant_type='nf4'.")

    adapters_cfg = cfg["dpo_adapters"]
    if adapters_cfg.get("ref_policy_mode") != "trl_native_peft_ref":
        raise ValueError("dpo_adapters.ref_policy_mode must be 'trl_native_peft_ref' for TRL 0.29.1.")
    if adapters_cfg.get("policy_adapter_name") != "default" or adapters_cfg.get("ref_adapter_name") != "ref":
        raise ValueError("TRL 0.29.1 native PEFT mode requires policy='default' and ref='ref'.")
    if int(adapters_cfg["expected_eos_token_id"]) != EXPECTED_EOS_TOKEN_ID:
        raise ValueError(f"Expected EOS token ID {EXPECTED_EOS_TOKEN_ID}.")
    if int(adapters_cfg["expected_pad_token_id"]) != EXPECTED_PAD_TOKEN_ID:
        raise ValueError(f"Expected PAD token ID {EXPECTED_PAD_TOKEN_ID}.")

    train_cfg = cfg["training"]
    if train_cfg.get("bf16", False):
        raise ValueError("bf16 must be False on NVIDIA T4 GPUs.")
    if not train_cfg.get("fp16", False):
        raise ValueError("fp16 must be True on NVIDIA T4 GPUs.")
    if float(train_cfg.get("beta", 0.0)) <= 0.0:
        raise ValueError("training.beta must be > 0.")
    if train_cfg.get("loss_type") != "sigmoid":
        raise ValueError(f"Expected sigmoid DPO loss_type, got {train_cfg.get('loss_type')!r}.")


def inspect_dpo_trl_compatibility(
    dpo_config_cls: Any | None = None,
    dpo_trainer_cls: Any | None = None,
) -> dict[str, Any]:
    """
    Inspect TRL 0.29.1 DPOConfig and DPOTrainer signatures and internal PEFT `"ref"` behavior.
    """
    is_live_trl = dpo_config_cls is None or dpo_trainer_cls is None
    if is_live_trl:
        from trl import DPOConfig, DPOTrainer

        dpo_config_cls = DPOConfig
        dpo_trainer_cls = DPOTrainer

    cfg_params = set(inspect.signature(dpo_config_cls.__init__).parameters.keys())
    trainer_params = set(inspect.signature(dpo_trainer_cls.__init__).parameters.keys())

    if "max_length" not in cfg_params:
        raise RuntimeError(
            f"Installed TRL DPOConfig does not expose `max_length`: available={sorted(cfg_params)}"
        )
    if "ref_model" not in trainer_params:
        raise RuntimeError(
            f"Installed TRL DPOTrainer does not expose `ref_model`: available={sorted(trainer_params)}"
        )

    if "processing_class" in trainer_params:
        tokenizer_arg = "processing_class"
    elif "tokenizer" in trainer_params:
        tokenizer_arg = "tokenizer"
    else:
        raise RuntimeError(
            f"DPOTrainer exposes neither `processing_class` nor `tokenizer`: available={sorted(trainer_params)}"
        )

    if "eval_strategy" in cfg_params:
        eval_strategy_arg = "eval_strategy"
    elif "evaluation_strategy" in cfg_params:
        eval_strategy_arg = "evaluation_strategy"
    else:
        raise RuntimeError("DPOConfig exposes neither `eval_strategy` nor `evaluation_strategy`.")

    has_ref_creation_logic = False
    has_quantized_bf16_cast = False
    has_use_adapter_ref = False
    try:
        trainer_src = inspect.getsource(dpo_trainer_cls)
        has_ref_creation_logic = 'add_adapter("ref"' in trainer_src or "add_adapter('ref'" in trainer_src
        has_quantized_bf16_cast = "to(torch.bfloat16)" in trainer_src
        has_use_adapter_ref = '"ref" in ' in trainer_src or "'ref' in " in trainer_src
    except (TypeError, OSError):
        pass

    if is_live_trl and not (has_ref_creation_logic and has_use_adapter_ref):
        raise RuntimeError(
            "Installed TRL DPOTrainer does not contain native PEFT `'ref'` adapter creation/routing. "
            "Refusing to run with ref_model=None because it would fall back to the untrained base model."
        )

    return {
        "has_model_adapter_name_arg": "model_adapter_name" in cfg_params,
        "has_ref_adapter_name_arg": "ref_adapter_name" in cfg_params,
        "has_native_peft_ref_creation": has_ref_creation_logic,
        "has_use_adapter_ref_routing": has_use_adapter_ref,
        "has_quantized_bf16_cast": has_quantized_bf16_cast,
        "has_precompute_ref_log_probs": "precompute_ref_log_probs" in cfg_params,
        "has_beta": "beta" in cfg_params,
        "has_loss_type": "loss_type" in cfg_params,
        "has_max_length": True,
        "has_max_prompt_length": "max_prompt_length" in cfg_params,
        "has_max_completion_length": "max_completion_length" in cfg_params,
        "has_warmup_ratio": "warmup_ratio" in cfg_params,
        "tokenizer_arg": tokenizer_arg,
        "eval_strategy_arg": eval_strategy_arg,
        "trainer_has_ref_model": "ref_model" in trainer_params,
    }


def verify_chatml_prompt_and_tokens(
    prompt_text: str,
    chosen_text: str,
    rejected_text: str,
    tokenizer: Any,
    max_prompt_length: int = DEFAULT_MAX_PROMPT_LENGTH,
    max_completion_length: int = DEFAULT_MAX_COMPLETION_LENGTH,
    max_length: int = DEFAULT_MAX_LENGTH,
) -> dict[str, int]:
    """Verify exact single-turn ChatML structure and bounded token lengths (including EOS)."""
    if not prompt_text.startswith("<|im_start|>system\n"):
        raise ValueError("Prompt missing leading ChatML system header.")
    if not prompt_text.endswith("<|im_start|>assistant\n"):
        raise ValueError("Prompt missing trailing ChatML assistant generation prefix.")
    if prompt_text.count("<|im_start|>system\n") != 1:
        raise ValueError("Prompt must not contain double-templated system headers.")
    if prompt_text.count("<|im_start|>assistant\n") != 1:
        raise ValueError("Prompt must contain exactly one assistant turn header.")
    if "<|im_end|>" in chosen_text or "<|im_end|>" in rejected_text:
        raise ValueError("Completion strings must not pre-embed <|im_end|> (TRL appends EOS).")

    p_len = len(encode_no_special(tokenizer, prompt_text))
    c_len = len(encode_no_special(tokenizer, chosen_text)) + 1
    r_len = len(encode_no_special(tokenizer, rejected_text)) + 1
    total_len = p_len + max(c_len, r_len)
    if p_len > max_prompt_length:
        raise ValueError(f"Prompt token length {p_len} exceeds {max_prompt_length}")
    if max(c_len, r_len) > max_completion_length:
        raise ValueError(f"Completion token length {max(c_len, r_len)} exceeds {max_completion_length}")
    if total_len > max_length:
        raise ValueError(f"Total pair token length {total_len} exceeds {max_length}")
    return {"prompt_tokens": p_len, "chosen_tokens": c_len, "rejected_tokens": r_len, "total_tokens": total_len}


def load_and_verify_dpo_datasets(
    cfg: dict[str, Any],
    tokenizer: Any | None = None,
    local_files_only: bool = True,
) -> dict[str, Any]:
    """
    Load finalized DPO train/eval preference files and verify counts, hashes,
    schema validity, ChatML/EOS invariants, and strict train-only provenance.
    """
    data_cfg = cfg["data"]
    adapters_cfg = cfg["dpo_adapters"]
    if tokenizer is None:
        tokenizer = load_qwen_tokenizer(
            model_id=cfg["model"]["model_id"],
            revision=cfg["model"]["revision"],
            local_files_only=local_files_only,
        )

    if (
        tokenizer.eos_token != adapters_cfg["expected_eos_token"]
        or tokenizer.eos_token_id != int(adapters_cfg["expected_eos_token_id"])
        or tokenizer.pad_token != adapters_cfg["expected_pad_token"]
        or tokenizer.pad_token_id != int(adapters_cfg["expected_pad_token_id"])
        or tokenizer.pad_token_id == tokenizer.eos_token_id
    ):
        raise ValueError(
            f"Tokenizer EOS/PAD mismatch: eos=({tokenizer.eos_token!r}, {tokenizer.eos_token_id}), "
            f"pad=({tokenizer.pad_token!r}, {tokenizer.pad_token_id})"
        )

    src_train_path = guard_only_train_path(REPO_ROOT / data_cfg["source_train_file"])
    checksums_path = REPO_ROOT / data_cfg["v1_checksums_file"]
    src_train_sha = verify_train_dataset_hash(src_train_path, checksums_path)

    train_file = REPO_ROOT / data_cfg["train_file"]
    eval_file = REPO_ROOT / data_cfg["eval_file"]
    manifest_file = REPO_ROOT / data_cfg["manifest_file"]
    for req in (train_file, eval_file, manifest_file):
        if not req.exists():
            raise FileNotFoundError(f"Required DPO file missing: {req}")

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    actual_train_sha = sha256_file(train_file)
    actual_eval_sha = sha256_file(eval_file)
    if manifest["pair_dataset_hashes"]["dpo_pairs_train"] != actual_train_sha:
        raise ValueError("dpo_pairs_train.jsonl SHA-256 does not match manifest.")
    if manifest["pair_dataset_hashes"]["dpo_pairs_eval"] != actual_eval_sha:
        raise ValueError("dpo_pairs_eval.jsonl SHA-256 does not match manifest.")

    train_records = [json.loads(l) for l in train_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    eval_records = [json.loads(l) for l in eval_file.read_text(encoding="utf-8").splitlines() if l.strip()]

    exp_tr = int(data_cfg["expected_train_count"])
    exp_ev = int(data_cfg["expected_eval_count"])
    exp_tot = int(data_cfg["expected_total_count"])
    if len(train_records) != exp_tr or len(eval_records) != exp_ev or (len(train_records) + len(eval_records)) != exp_tot:
        raise ValueError(
            f"Expected {exp_tr}/{exp_ev}/{exp_tot} pairs, found "
            f"{len(train_records)}/{len(eval_records)}/{len(train_records) + len(eval_records)}"
        )

    raw_train = [json.loads(l) for l in src_train_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    max_p = int(data_cfg["max_prompt_length"])
    max_c = int(data_cfg["max_completion_length"])
    max_tot = int(data_cfg["max_length"])

    all_records = train_records + eval_records
    seen_indices: set[int] = set()
    max_seen_total = 0
    for rec in all_records:
        for field in REQUIRED_RECORD_FIELDS:
            if field not in rec:
                raise ValueError(f"Missing field {field} in DPO record.")
        src_idx = int(rec["source_row_index"])
        if src_idx in seen_indices:
            raise ValueError(f"Duplicate source_row_index {src_idx} across DPO splits.")
        seen_indices.add(src_idx)

        src_row = raw_train[src_idx - 1]
        if rec["source_fingerprint"] != row_fingerprint(src_row):
            raise ValueError(f"Source fingerprint mismatch on row {src_idx}.")
        ok, errs = validate_preference_record(rec, src_row)
        if not ok:
            raise ValueError(f"Schema/validation failed on row {src_idx}: {errs}")

        tok_info = verify_chatml_prompt_and_tokens(
            rec["prompt"], rec["chosen"], rec["rejected"], tokenizer,
            max_prompt_length=max_p, max_completion_length=max_c, max_length=max_tot,
        )
        max_seen_total = max(max_seen_total, tok_info["total_tokens"])

    train_pfps = {text_fingerprint(r["prompt"]) for r in train_records}
    eval_pfps = {text_fingerprint(r["prompt"]) for r in eval_records}
    if len(train_pfps) != len(train_records) or len(eval_pfps) != len(eval_records):
        raise ValueError("Duplicate prompts found within train or eval DPO split.")
    if train_pfps & eval_pfps:
        raise ValueError("Train/eval prompt fingerprint overlap detected.")

    return {
        "train": train_records,
        "eval": eval_records,
        "manifest": manifest,
        "hashes": {
            "source_train_sha256": src_train_sha,
            "dpo_pairs_train": actual_train_sha,
            "dpo_pairs_eval": actual_eval_sha,
        },
        "max_observed_total_tokens": max_seen_total,
    }


def snapshot_adapter_weights(model: Any, adapter_name: str = "default") -> dict[str, Any]:
    """Capture a CPU clone of an adapter's LoRA parameters prior to trainer mutations."""
    return {
        name: param.detach().clone().cpu()
        for name, param in model.named_parameters()
        if f".{adapter_name}." in name and "lora_" in name
    }


def load_sft_policy_model(cfg: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """
    Load pinned 4-bit NF4 base model once and attach `experiments/sft_v1/adapter/` ONCE
    as `"default"` (`is_trainable=True`) so TRL 0.29.1 creates `"ref"` automatically.
    """
    import torch
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM

    m_cfg = cfg["model"]
    t_cfg = cfg["training"]
    sft_adapter_dir = (REPO_ROOT / m_cfg["sft_adapter_dir"]).resolve()
    if not sft_adapter_dir.exists():
        raise FileNotFoundError(f"SFT V1 adapter directory not found: {sft_adapter_dir}")

    device_map: dict[str, int] | str = {"": 0} if torch.cuda.is_available() else "auto"
    bnb_cfg = build_bnb_config(cfg)
    base_model = AutoModelForCausalLM.from_pretrained(
        m_cfg["model_id"],
        revision=m_cfg["revision"],
        quantization_config=bnb_cfg,
        torch_dtype=torch.float16,
        attn_implementation=m_cfg["attn_implementation"],
        device_map=device_map,
    )
    base_model.config.use_cache = bool(m_cfg["use_cache"])

    gc_kwargs = dict(t_cfg.get("gradient_checkpointing_kwargs", {"use_reentrant": False}))
    prep_sig = inspect.signature(prepare_model_for_kbit_training).parameters
    if "gradient_checkpointing_kwargs" in prep_sig:
        base_model = prepare_model_for_kbit_training(
            base_model,
            use_gradient_checkpointing=bool(t_cfg["gradient_checkpointing"]),
            gradient_checkpointing_kwargs=gc_kwargs,
        )
    else:
        base_model = prepare_model_for_kbit_training(
            base_model,
            use_gradient_checkpointing=bool(t_cfg["gradient_checkpointing"]),
        )
    base_model.config.use_cache = False

    model = PeftModel.from_pretrained(
        base_model,
        str(sft_adapter_dir),
        adapter_name="default",
        is_trainable=True,
    )
    model.set_adapter("default")
    sft_snapshot = snapshot_adapter_weights(model, adapter_name="default")
    if not sft_snapshot:
        raise RuntimeError("No LoRA parameters found for loaded `'default'` SFT V1 adapter.")
    return model, sft_snapshot


def inspect_and_restore_t4_adapter_dtypes(
    model: Any,
    sft_snapshot: dict[str, Any] | None = None,
    policy_name: str = "default",
    ref_name: str = "ref",
) -> dict[str, Any]:
    """
    Inspect adapter parameter dtypes after DPOTrainer.__init__ and restore T4-safe precision:
      - Re-activate `policy_name` (`default`) so PEFT marks only `default` trainable.
      - `default` trainable LoRA params -> FP32 (required for FP16 AMP + GradScaler on T4 SM 7.5;
        replaces TRL's internal quantized `bfloat16` cast without BF16 truncation if sft_snapshot provided)
      - `ref` reference LoRA params -> frozen (`requires_grad=False`) exact SFT V1 copy in FP32
        (zero truncation vs SFT V1 and never touched by GradScaler/optimizer).
    """
    import torch

    active_before_restore = getattr(model, "active_adapter", None)
    if hasattr(model, "set_adapter"):
        model.set_adapter(policy_name)

    raw_policy_dtypes: set[str] = set()
    raw_ref_dtypes: set[str] = set()
    policy_trainable = 0
    ref_frozen = 0
    policy_tensor_count = 0
    ref_tensor_count = 0

    for name, param in model.named_parameters():
        if f".{ref_name}." in name:
            raw_ref_dtypes.add(str(param.dtype))
            param.requires_grad = False
            if sft_snapshot is not None:
                default_key = name.replace(f".{ref_name}.", f".{policy_name}.")
                if default_key in sft_snapshot:
                    param.data = sft_snapshot[default_key].to(device=param.device, dtype=torch.float32).clone()
                else:
                    param.data = param.data.to(dtype=torch.float32)
            else:
                param.data = param.data.to(dtype=torch.float32)
            ref_frozen += param.numel()
            ref_tensor_count += 1
        elif f".{policy_name}." in name and "lora_" in name:
            raw_policy_dtypes.add(str(param.dtype))
            param.requires_grad = True
            if sft_snapshot is not None and name in sft_snapshot:
                param.data = sft_snapshot[name].to(device=param.device, dtype=torch.float32).clone()
            else:
                param.data = param.data.to(dtype=torch.float32)
            policy_trainable += param.numel()
            policy_tensor_count += 1
        elif param.requires_grad:
            raise RuntimeError(f"Unexpected trainable base/unintended parameter outside `{policy_name}`: {name}")

    if policy_trainable == 0:
        raise RuntimeError(f"Zero trainable parameters found for adapter `{policy_name}`.")
    if ref_frozen == 0:
        raise RuntimeError(f"Zero frozen parameters found for TRL reference adapter `{ref_name}`.")

    return {
        "active_adapter_after_trl_init": str(active_before_restore),
        "active_adapter_after_restore": str(getattr(model, "active_adapter", None)),
        "adapters_in_peft_config": sorted(getattr(model, "peft_config", {}).keys()),
        "raw_policy_dtypes_after_trl_init": sorted(raw_policy_dtypes),
        "raw_ref_dtypes_after_trl_init": sorted(raw_ref_dtypes),
        "restored_policy_dtype": "torch.float32",
        "restored_ref_dtype": "torch.float32",
        "policy_trainable_params": policy_trainable,
        "policy_trainable_tensors": policy_tensor_count,
        "ref_frozen_params": ref_frozen,
        "ref_frozen_tensors": ref_tensor_count,
    }


def verify_trl_ref_adapter_parity(
    model: Any,
    tokenizer: Any,
    sample_record: dict[str, Any],
    sft_snapshot: dict[str, Any] | None = None,
    policy_name: str = "default",
    ref_name: str = "ref",
) -> dict[str, float]:
    """
    Verify all TRL 0.29.1 reference-adapter invariants after DPOTrainer initialization:
      - Both `default` and `ref` exist in `model.peft_config`.
      - `default` matches original SFT V1 snapshot (if provided).
      - `ref` weights match `default` weights within tolerance (`<= 1e-4`).
      - `ref` params are frozen; `default` LoRA params are trainable; no base params are trainable.
      - Step-0 logits from `default` and `ref` match within `1e-4`.
      - Disabling adapters yields different logits (`> 1e-3`), proving `ref` is SFT V1, not base.
    """
    import torch

    loaded = set(getattr(model, "peft_config", {}).keys())
    if {policy_name, ref_name} - loaded:
        raise RuntimeError(f"Expected adapters {{{policy_name!r}, {ref_name!r}}}, found {sorted(loaded)}")

    params_by_name = dict(model.named_parameters())
    default_vs_sft_max = 0.0
    ref_vs_default_max = 0.0
    for name, param in params_by_name.items():
        if f".{ref_name}." in name:
            if param.requires_grad:
                raise AssertionError(f"Reference parameter must be frozen: {name}")
        elif f".{policy_name}." in name and "lora_" in name:
            if not param.requires_grad:
                raise AssertionError(f"Policy parameter must be trainable: {name}")
            if sft_snapshot is not None and name in sft_snapshot:
                diff_sft = float((param.detach().cpu().float() - sft_snapshot[name].float()).abs().max().item())
                default_vs_sft_max = max(default_vs_sft_max, diff_sft)
            ref_key = name.replace(f".{policy_name}.", f".{ref_name}.")
            if ref_key not in params_by_name:
                raise AssertionError(f"Missing matching reference parameter: {ref_key}")
            diff_ref = float(
                (param.detach().cpu().float() - params_by_name[ref_key].detach().cpu().float()).abs().max().item()
            )
            ref_vs_default_max = max(ref_vs_default_max, diff_ref)
        elif param.requires_grad:
            raise AssertionError(f"Unintended trainable parameter outside `{policy_name}`: {name}")

    if sft_snapshot is not None and default_vs_sft_max > 1e-4:
        raise AssertionError(f"`{policy_name}` weights diverged from SFT V1 snapshot: {default_vs_sft_max}")
    if ref_vs_default_max > 1e-4:
        raise AssertionError(f"`{ref_name}` weights diverged from `{policy_name}` at init: {ref_vs_default_max}")

    text = sample_record["prompt"] + sample_record["chosen"]
    enc = tokenizer(text, return_tensors="pt", add_special_tokens=False)
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in enc.items()}

    was_training = model.training
    model.eval()
    with torch.inference_mode():
        model.set_adapter(policy_name)
        logits_default = model(**inputs).logits.detach().float().cpu()

        model.set_adapter(ref_name)
        logits_ref = model(**inputs).logits.detach().float().cpu()

        with model.disable_adapter():
            logits_base = model(**inputs).logits.detach().float().cpu()

    model.set_adapter(policy_name)
    if was_training:
        model.train()

    default_vs_ref_logits = float((logits_default - logits_ref).abs().max().item())
    ref_vs_base_logits = float((logits_ref - logits_base).abs().max().item())
    if default_vs_ref_logits > 1e-4:
        raise AssertionError(f"Step-0 `{policy_name}` vs `{ref_name}` logit mismatch: {default_vs_ref_logits}")
    if ref_vs_base_logits < 1e-3:
        raise AssertionError(
            f"`{ref_name}` logits match disabled base model ({ref_vs_base_logits}); reference is NOT SFT V1!"
        )

    return {
        "default_vs_sft_weight_max_diff": round(default_vs_sft_max, 6),
        "ref_vs_default_weight_max_diff": round(ref_vs_default_max, 6),
        "step0_default_vs_ref_logits_max_diff": round(default_vs_ref_logits, 6),
        "step0_ref_vs_untrained_base_logits_max_diff": round(ref_vs_base_logits, 6),
    }


def build_dpo_config(
    cfg: dict[str, Any],
    trl_compat: dict[str, Any],
    num_train_examples: int = 349,
    output_dir_override: str | None = None,
    disable_eval_and_save: bool = False,
    max_steps: int = -1,
    grad_accum_override: int | None = None,
    precompute_override: bool | None = None,
    warmup_ratio_override: float | None = None,
):
    """Instantiate TRL 0.29.1 DPOConfig without removed model/ref adapter-name args."""
    from trl import DPOConfig

    t_cfg = cfg["training"]
    d_cfg = cfg["data"]
    out_dir = output_dir_override or str((REPO_ROOT / cfg["checkpoint_dir"]).resolve())
    grad_accum = int(grad_accum_override if grad_accum_override is not None else t_cfg["gradient_accumulation_steps"])
    precompute = bool(precompute_override if precompute_override is not None else t_cfg["precompute_ref_log_probs"])

    kwargs: dict[str, Any] = {
        "output_dir": out_dir,
        "per_device_train_batch_size": int(t_cfg["per_device_train_batch_size"]),
        "per_device_eval_batch_size": int(t_cfg["per_device_eval_batch_size"]),
        "gradient_accumulation_steps": grad_accum,
        "num_train_epochs": float(t_cfg["num_train_epochs"]),
        "learning_rate": float(t_cfg["learning_rate"]),
        "lr_scheduler_type": t_cfg["lr_scheduler_type"],
        "max_grad_norm": float(t_cfg["max_grad_norm"]),
        "fp16": bool(t_cfg["fp16"]),
        "bf16": bool(t_cfg["bf16"]),
        "optim": t_cfg["optim"],
        "gradient_checkpointing": bool(t_cfg["gradient_checkpointing"]),
        "gradient_checkpointing_kwargs": dict(t_cfg["gradient_checkpointing_kwargs"]),
        "logging_steps": 1 if max_steps > 0 else int(t_cfg["logging_steps"]),
        "report_to": t_cfg["report_to"],
        "seed": int(cfg["seed"]),
        "data_seed": int(cfg["seed"]),
        "max_length": int(d_cfg["max_length"]),
        "remove_unused_columns": False,
    }
    if max_steps > 0:
        kwargs["max_steps"] = int(max_steps)

    if disable_eval_and_save:
        kwargs[trl_compat["eval_strategy_arg"]] = "no"
        kwargs["save_strategy"] = "no"
        kwargs["load_best_model_at_end"] = False
    else:
        kwargs[trl_compat["eval_strategy_arg"]] = t_cfg["eval_strategy"]
        kwargs["eval_steps"] = int(t_cfg["eval_steps"])
        kwargs["save_strategy"] = t_cfg["save_strategy"]
        kwargs["save_steps"] = int(t_cfg["save_steps"])
        kwargs["save_total_limit"] = int(t_cfg["save_total_limit"])
        kwargs["load_best_model_at_end"] = bool(t_cfg["load_best_model_at_end"])
        kwargs["metric_for_best_model"] = t_cfg["metric_for_best_model"]
        kwargs["greater_is_better"] = bool(t_cfg["greater_is_better"])

    if trl_compat.get("has_beta", True):
        kwargs["beta"] = float(t_cfg["beta"])
    if trl_compat.get("has_loss_type", True):
        kwargs["loss_type"] = t_cfg["loss_type"]
    if trl_compat.get("has_precompute_ref_log_probs", True):
        kwargs["precompute_ref_log_probs"] = precompute
    if trl_compat.get("has_max_prompt_length"):
        kwargs["max_prompt_length"] = int(d_cfg["max_prompt_length"])
    if trl_compat.get("has_max_completion_length"):
        kwargs["max_completion_length"] = int(d_cfg["max_completion_length"])

    warmup_ratio = float(warmup_ratio_override if warmup_ratio_override is not None else t_cfg["warmup_ratio"])
    if warmup_ratio <= 0.0:
        if trl_compat.get("has_warmup_ratio", True):
            kwargs["warmup_ratio"] = 0.0
        else:
            kwargs["warmup_steps"] = 0
    elif trl_compat.get("has_warmup_ratio", True):
        kwargs["warmup_ratio"] = warmup_ratio
    else:
        eff_bs = int(t_cfg["per_device_train_batch_size"]) * grad_accum
        steps_per_epoch = max(1, math.ceil(num_train_examples / eff_bs))
        total_steps = max_steps if max_steps > 0 else int(steps_per_epoch * float(t_cfg["num_train_epochs"]))
        kwargs["warmup_steps"] = max(1, math.ceil(total_steps * warmup_ratio))

    return DPOConfig(**kwargs)


def build_dpo_trainer(
    model: Any,
    tokenizer: Any,
    train_records: list[dict[str, Any]],
    eval_records: list[dict[str, Any]],
    cfg: dict[str, Any],
    trl_compat: dict[str, Any],
    dpo_args: Any | None = None,
    sft_snapshot: dict[str, Any] | None = None,
) -> tuple[Any, dict[str, Any], dict[str, float]]:
    """
    Instantiate TRL 0.29.1 DPOTrainer (`ref_model=None`), immediately inspect & restore
    T4-safe adapter dtypes, and verify `"default"` / `"ref"` parity before any training step.
    """
    from datasets import Dataset
    from trl import DPOTrainer

    train_ds = Dataset.from_list(
        [{"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]} for r in train_records]
    )
    eval_ds = Dataset.from_list(
        [{"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]} for r in eval_records]
    )

    if dpo_args is None:
        dpo_args = build_dpo_config(cfg, trl_compat, num_train_examples=len(train_records))

    if sft_snapshot is None:
        sft_snapshot = snapshot_adapter_weights(model, adapter_name="default")

    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=dpo_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        **{trl_compat["tokenizer_arg"]: tokenizer},
    )

    a_cfg = cfg["dpo_adapters"]
    dtype_report = inspect_and_restore_t4_adapter_dtypes(
        trainer.model,
        sft_snapshot=sft_snapshot,
        policy_name=a_cfg["policy_adapter_name"],
        ref_name=a_cfg["ref_adapter_name"],
    )
    parity_report = verify_trl_ref_adapter_parity(
        trainer.model,
        tokenizer,
        train_records[0],
        sft_snapshot=sft_snapshot,
        policy_name=a_cfg["policy_adapter_name"],
        ref_name=a_cfg["ref_adapter_name"],
    )
    return trainer, dtype_report, parity_report


def _collect_smoke_diagnostics_and_hook(
    trainer: Any,
    policy_name: str,
    ref_name: str,
) -> dict[str, Any]:
    """Attach non-invasive read-only hooks to verify optimizer params, grads, LR, and step execution."""
    import torch

    diag: dict[str, Any] = {
        "optimizer_param_ids_total": None,
        "policy_param_ids_total": None,
        "policy_param_ids_covered": None,
        "policy_param_ids_missing": None,
        "ref_or_base_param_ids_in_optimizer": None,
        "policy_grad_present_count": None,
        "policy_grad_nonzero_count": None,
        "ref_grad_present_count": None,
        "base_grad_present_count": None,
        "all_grads_finite": None,
        "policy_grad_norm_unscaled": None,
        "optimizer_lr_at_step": None,
        "scaler_scale_before": None,
        "scaler_scale_after": None,
        "raw_optimizer_step_invocations": 0,
    }

    if hasattr(trainer, "create_optimizer"):
        orig_create_opt = trainer.create_optimizer

        def _wrapped_create_optimizer(*c_args, **c_kwargs):
            opt = orig_create_opt(*c_args, **c_kwargs)
            actual_opt = trainer.optimizer
            opt_ids = {id(p) for g in actual_opt.param_groups for p in g["params"]}
            policy_ids = {
                id(p)
                for n, p in trainer.model.named_parameters()
                if f".{policy_name}." in n and "lora_" in n and p.requires_grad
            }
            ref_or_base_ids = {
                id(p)
                for n, p in trainer.model.named_parameters()
                if not (f".{policy_name}." in n and "lora_" in n)
            }
            diag["optimizer_param_ids_total"] = len(opt_ids)
            diag["policy_param_ids_total"] = len(policy_ids)
            diag["policy_param_ids_covered"] = len(policy_ids & opt_ids)
            diag["policy_param_ids_missing"] = len(policy_ids - opt_ids)
            diag["ref_or_base_param_ids_in_optimizer"] = len(ref_or_base_ids & opt_ids)

            if diag["policy_param_ids_missing"] != 0:
                raise AssertionError(
                    f"{diag['policy_param_ids_missing']} trainable `{policy_name}` params missing from optimizer!"
                )
            if diag["ref_or_base_param_ids_in_optimizer"] != 0:
                raise AssertionError(
                    f"{diag['ref_or_base_param_ids_in_optimizer']} non-policy/reference params included in optimizer!"
                )

            raw_opt = getattr(actual_opt, "optimizer", actual_opt)
            if hasattr(raw_opt, "register_step_pre_hook"):
                def _step_pre_hook(opt_instance, s_args, s_kwargs):
                    diag["optimizer_lr_at_step"] = float(actual_opt.param_groups[0]["lr"])
                    diag["raw_optimizer_step_invocations"] += 1

                raw_opt.register_step_pre_hook(_step_pre_hook)
            return opt

        trainer.create_optimizer = _wrapped_create_optimizer

    if hasattr(trainer, "training_step"):
        orig_train_step = trainer.training_step

        def _wrapped_training_step(model_arg, inputs_arg, *t_args, **t_kwargs):
            scaler = getattr(getattr(trainer, "accelerator", None), "scaler", None)
            if scaler is not None and diag["scaler_scale_before"] is None:
                diag["scaler_scale_before"] = float(scaler.get_scale())

            loss_out = orig_train_step(model_arg, inputs_arg, *t_args, **t_kwargs)

            scale_div = float(scaler.get_scale()) if (scaler is not None and scaler.is_enabled()) else 1.0
            pol_grad_present = 0
            pol_grad_nonzero = 0
            ref_grad_present = 0
            base_grad_present = 0
            all_finite = True
            sq_norm = 0.0

            for name, param in trainer.model.named_parameters():
                if param.grad is None:
                    continue
                g = param.grad.detach().float()
                if not torch.isfinite(g).all().item():
                    all_finite = False
                if f".{ref_name}." in name:
                    ref_grad_present += 1
                elif f".{policy_name}." in name and "lora_" in name:
                    pol_grad_present += 1
                    gnorm = float(g.norm().item()) / max(scale_div, 1e-12)
                    if gnorm > 0.0:
                        pol_grad_nonzero += 1
                    sq_norm += gnorm * gnorm
                else:
                    base_grad_present += 1

            diag["policy_grad_present_count"] = pol_grad_present
            diag["policy_grad_nonzero_count"] = pol_grad_nonzero
            diag["ref_grad_present_count"] = ref_grad_present
            diag["base_grad_present_count"] = base_grad_present
            diag["all_grads_finite"] = all_finite
            diag["policy_grad_norm_unscaled"] = round(math.sqrt(sq_norm), 6)
            return loss_out

        trainer.training_step = _wrapped_training_step

    return diag


def run_dpo_smoke_test(
    model: Any,
    tokenizer: Any,
    dpo_data: dict[str, Any],
    cfg: dict[str, Any],
    trl_compat: dict[str, Any],
    sft_snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Run a 1-step DPO smoke test in a temp directory on T4 using `precompute_ref_log_probs=False`
    and `warmup_ratio=0.0` (so Step 1 executes at full configured LR rather than warmup LR=0):
      - Verifies Step-0 parity (`default` == `ref` != base).
      - Inspects active adapter, requires_grad counts, optimizer param IDs, grad norm & finiteness.
      - Runs 1 optimizer step (`max_steps=1`, `grad_accum=1`).
      - Confirms finite loss, `"default"` weights changed (`> 0`), and `"ref"` stayed unchanged (`== 0`).
    """
    import torch

    a_cfg = cfg["dpo_adapters"]
    policy_name = a_cfg["policy_adapter_name"]
    ref_name = a_cfg["ref_adapter_name"]
    active_before_trainer = str(getattr(model, "active_adapter", None))
    if sft_snapshot is None:
        sft_snapshot = snapshot_adapter_weights(model, adapter_name=policy_name)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    with tempfile.TemporaryDirectory() as tmp_dir:
        smoke_args = build_dpo_config(
            cfg,
            trl_compat,
            num_train_examples=2,
            output_dir_override=tmp_dir,
            disable_eval_and_save=True,
            max_steps=1,
            grad_accum_override=1,
            precompute_override=False,
            warmup_ratio_override=0.0,
        )
        trainer, dtype_report, parity_report = build_dpo_trainer(
            model=model,
            tokenizer=tokenizer,
            train_records=dpo_data["train"][:2],
            eval_records=dpo_data["eval"][:2],
            cfg=cfg,
            trl_compat=trl_compat,
            dpo_args=smoke_args,
            sft_snapshot=sft_snapshot,
        )

        diag = _collect_smoke_diagnostics_and_hook(trainer, policy_name=policy_name, ref_name=ref_name)
        diag["active_adapter_before_trainer_init"] = active_before_trainer

        ref_before = {
            name: param.detach().clone().cpu().float()
            for name, param in trainer.model.named_parameters()
            if f".{ref_name}." in name
        }
        train_out = trainer.train()

        scaler = getattr(getattr(trainer, "accelerator", None), "scaler", None)
        if scaler is not None:
            diag["scaler_scale_after"] = float(scaler.get_scale())
        diag["global_step_after"] = int(getattr(getattr(trainer, "state", None), "global_step", 1))

    loss_val = float(train_out.training_loss)
    if not math.isfinite(loss_val):
        raise AssertionError(f"Smoke test produced non-finite training loss: {loss_val}")

    if diag["all_grads_finite"] is False:
        raise AssertionError(f"Non-finite gradients detected during smoke step: {diag}")
    if diag["policy_grad_norm_unscaled"] is not None and diag["policy_grad_norm_unscaled"] <= 0.0:
        raise AssertionError(f"Zero policy gradient norm detected during smoke step: {diag}")
    if diag["ref_grad_present_count"] not in (None, 0):
        raise AssertionError(f"Frozen reference adapter received gradients: {diag['ref_grad_present_count']}")

    policy_delta = max(
        float((param.detach().cpu().float() - sft_snapshot[name].float()).abs().max().item())
        for name, param in trainer.model.named_parameters()
        if name in sft_snapshot
    )
    ref_delta = max(
        float((param.detach().cpu().float() - ref_before[name]).abs().max().item())
        for name, param in trainer.model.named_parameters()
        if name in ref_before
    )

    if policy_delta <= 0.0:
        raise AssertionError(
            f"Policy adapter `'default'` weights did not change after 1 optimizer step! diagnostics={json.dumps(diag)}"
        )
    if ref_delta > 0.0:
        raise AssertionError(f"Reference adapter `'ref'` weights drifted after optimizer step: {ref_delta}")

    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 2)
        if torch.cuda.is_available()
        else 0.0
    )
    return {
        "dtype_report": dtype_report,
        "step0_parity": parity_report,
        "smoke_diagnostics": diag,
        "smoke_train_loss": round(loss_val, 4),
        "post_step_policy_max_weight_delta": round(policy_delta, 8),
        "post_step_ref_max_weight_delta": ref_delta,
        "peak_vram_gb": peak_vram_gb,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Schema-Align SLM DPO preflight, smoke test, and gated training.")
    parser.add_argument("--config", default=str(DEFAULT_DPO_CONFIG_PATH))
    parser.add_argument(
        "--mode",
        choices=["validate", "smoke-test", "train"],
        default="validate",
        help="Default is 'validate' (no training). 'train' requires --confirm-train.",
    )
    parser.add_argument("--confirm-train", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    validate_dpo_config(cfg)
    pkg_versions = collect_package_versions()
    print("Package versions:", json.dumps(pkg_versions, indent=2))

    tokenizer = load_qwen_tokenizer(
        model_id=cfg["model"]["model_id"],
        revision=cfg["model"]["revision"],
        local_files_only=args.local_files_only,
    )
    dpo_data = load_and_verify_dpo_datasets(cfg, tokenizer=tokenizer, local_files_only=args.local_files_only)
    print(
        f"Verified DPO data: train={len(dpo_data['train'])}, eval={len(dpo_data['eval'])}, "
        f"max_observed_total_tokens={dpo_data['max_observed_total_tokens']}"
    )

    if args.mode == "validate":
        try:
            trl_compat = inspect_dpo_trl_compatibility()
            print("TRL DPO compatibility:", json.dumps(trl_compat, indent=2))
        except ImportError as exc:
            print(f"TRL/Transformers not installed locally ({exc}); skipping live TRL signature check.")
        return

    trl_compat = inspect_dpo_trl_compatibility()
    model, sft_snapshot = load_sft_policy_model(cfg)

    if args.mode == "smoke-test":
        metrics = run_dpo_smoke_test(model, tokenizer, dpo_data, cfg, trl_compat, sft_snapshot=sft_snapshot)
        print("DPO smoke test metrics:", json.dumps(metrics, indent=2))
        return

    if args.mode == "train":
        if not args.confirm_train:
            raise SystemExit("Refusing full DPO training without --confirm-train flag.")

        trainer, dtype_report, parity_report = build_dpo_trainer(
            model=model,
            tokenizer=tokenizer,
            train_records=dpo_data["train"],
            eval_records=dpo_data["eval"],
            cfg=cfg,
            trl_compat=trl_compat,
            sft_snapshot=sft_snapshot,
        )
        print("Adapter dtype report:", json.dumps(dtype_report, indent=2))
        print("Step-0 parity report:", json.dumps(parity_report, indent=2))

        train_result = trainer.train()
        eval_metrics = trainer.evaluate()

        adapter_out = (REPO_ROOT / cfg["output_dir"]).resolve()
        adapter_out.mkdir(parents=True, exist_ok=True)
        trainer.model.set_adapter(cfg["dpo_adapters"]["policy_adapter_name"])
        trainer.save_model(str(adapter_out))
        tokenizer.save_pretrained(str(adapter_out))
        trainer.save_state()

        meta_dir = (REPO_ROOT / cfg["metadata_dir"]).resolve()
        (meta_dir / "training_effective_config.json").write_text(
            json.dumps(
                {
                    "config": cfg,
                    "trl_compatibility": trl_compat,
                    "dtype_report": dtype_report,
                    "step0_parity": parity_report,
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        (meta_dir / "training_package_versions.json").write_text(
            json.dumps(pkg_versions, indent=2) + "\n", encoding="utf-8"
        )
        (meta_dir / "dpo_training_logs.json").write_text(
            json.dumps(trainer.state.log_history, indent=2) + "\n", encoding="utf-8"
        )
        (meta_dir / "dpo_eval_metrics.json").write_text(
            json.dumps({"train_metrics": train_result.metrics, "eval_metrics": eval_metrics}, indent=2) + "\n",
            encoding="utf-8",
        )
        print("DPO training complete. Eval metrics:", json.dumps(eval_metrics, indent=2))


if __name__ == "__main__":
    main()
