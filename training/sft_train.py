"""
sft_train.py
============
Reusable QLoRA Supervised Fine-Tuning module for Schema-Align SLM.

Supports:
  - Dynamic TRL API signature inspection (completion_only_loss, max_length/max_seq_length,
    processing_class/tokenizer, eval_strategy/evaluation_strategy)
  - 4-bit NF4 QLoRA loading on NVIDIA T4 (FP16 compute, SDPA attention, no FlashAttention-2)
  - Strict prompt-completion loss masking & zero test-set access
  - Artifact persistence under experiments/sft_v1/

By default runs in `validate` mode; full training requires `--mode train --confirm-train`.
"""

from __future__ import annotations

import argparse
import importlib.metadata as importlib_md
import inspect
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.prepare_sft_data import (  # noqa: E402
    DEFAULT_CONFIG_PATH,
    guard_not_test_path,
    load_qwen_tokenizer,
    load_yaml_config,
    prepare_sft_datasets,
    save_sft_artifacts,
)

DISALLOWED_TARGET_MODULES = {"lm_head", "embed_tokens"}


def collect_package_versions() -> dict[str, Any]:
    """Collect versions of runtime ML dependencies and GPU info if available."""
    packages = [
        "torch",
        "transformers",
        "trl",
        "peft",
        "bitsandbytes",
        "accelerate",
        "datasets",
        "huggingface_hub",
        "tokenizers",
    ]
    versions: dict[str, Any] = {"python": sys.version.split()[0]}
    for pkg in packages:
        try:
            versions[pkg] = importlib_md.version(pkg)
        except importlib_md.PackageNotFoundError:
            versions[pkg] = "NOT INSTALLED"

    try:
        import torch

        versions["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            versions["gpu_name"] = props.name
            versions["gpu_compute_capability"] = f"{props.major}.{props.minor}"
            versions["gpu_vram_gb"] = round(props.total_memory / (1024**3), 2)
    except Exception as exc:
        versions["cuda_check_error"] = str(exc)
    return versions


def inspect_trl_compatibility(
    sft_config_cls: Any | None = None,
    sft_trainer_cls: Any | None = None,
) -> dict[str, str]:
    """
    Inspect SFTConfig and SFTTrainer signatures and verify required capabilities.

    Fails loudly if `completion_only_loss` is unavailable rather than silently
    switching masking implementations.
    """
    if sft_config_cls is None or sft_trainer_cls is None:
        from trl import SFTConfig, SFTTrainer

        sft_config_cls = SFTConfig
        sft_trainer_cls = SFTTrainer

    cfg_params = set(inspect.signature(sft_config_cls.__init__).parameters.keys())
    trainer_params = set(inspect.signature(sft_trainer_cls.__init__).parameters.keys())

    if "completion_only_loss" not in cfg_params:
        raise RuntimeError(
            "Installed TRL SFTConfig does not support `completion_only_loss`. "
            "Upgrade TRL (`pip install 'trl>=0.16.0,<1.0.0'`) rather than falling back "
            "to an unverified masking mechanism."
        )

    if "max_length" in cfg_params:
        max_length_arg = "max_length"
    elif "max_seq_length" in cfg_params:
        max_length_arg = "max_seq_length"
    else:
        raise RuntimeError(
            "SFTConfig exposes neither `max_length` nor `max_seq_length`: "
            f"available={sorted(cfg_params)}"
        )

    if "processing_class" in trainer_params:
        tokenizer_arg = "processing_class"
    elif "tokenizer" in trainer_params:
        tokenizer_arg = "tokenizer"
    else:
        raise RuntimeError(
            "SFTTrainer exposes neither `processing_class` nor `tokenizer`: "
            f"available={sorted(trainer_params)}"
        )

    if "eval_strategy" in cfg_params:
        eval_strategy_arg = "eval_strategy"
    elif "evaluation_strategy" in cfg_params:
        eval_strategy_arg = "evaluation_strategy"
    else:
        raise RuntimeError("SFTConfig exposes neither `eval_strategy` nor `evaluation_strategy`.")

    return {
        "completion_only_loss_arg": "completion_only_loss",
        "max_length_arg": max_length_arg,
        "tokenizer_arg": tokenizer_arg,
        "eval_strategy_arg": eval_strategy_arg,
        "has_packing": str("packing" in cfg_params),
        "has_dataset_text_field": str("dataset_text_field" in cfg_params),
    }


def validate_training_config(cfg: dict[str, Any]) -> None:
    """Validate SFT configuration invariants before loading model or data."""
    data_cfg = cfg["data"]
    guard_not_test_path(data_cfg["train_file"])
    guard_not_test_path(data_cfg["val_file"])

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

    lora_cfg = cfg["lora"]
    bad_targets = set(lora_cfg["target_modules"]) & DISALLOWED_TARGET_MODULES
    if bad_targets:
        raise ValueError(f"Disallowed LoRA target modules: {sorted(bad_targets)}")

    train_cfg = cfg["training"]
    if train_cfg.get("bf16", False):
        raise ValueError("bf16 must be False on NVIDIA T4 GPUs.")
    if not train_cfg.get("fp16", False):
        raise ValueError("fp16 must be True on NVIDIA T4 GPUs.")
    if not train_cfg.get("completion_only_loss", False):
        raise ValueError("completion_only_loss must be True.")
    if train_cfg.get("packing", False):
        raise ValueError("packing must remain False for verified prompt-completion boundaries.")


def _resolve_torch_dtype(name: str):
    import torch

    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported torch dtype: {name!r}")
    return mapping[name]


def build_bnb_config(cfg: dict[str, Any]):
    """Construct BitsAndBytesConfig for 4-bit NF4 QLoRA on T4."""
    from transformers import BitsAndBytesConfig

    q = cfg["quantization"]
    return BitsAndBytesConfig(
        load_in_4bit=bool(q["load_in_4bit"]),
        bnb_4bit_quant_type=q["bnb_4bit_quant_type"],
        bnb_4bit_use_double_quant=bool(q["bnb_4bit_use_double_quant"]),
        bnb_4bit_compute_dtype=_resolve_torch_dtype(q["bnb_4bit_compute_dtype"]),
    )


def build_lora_config(cfg: dict[str, Any]):
    """Construct PEFT LoraConfig targeting attention and MLP projections."""
    from peft import LoraConfig

    l_cfg = cfg["lora"]
    return LoraConfig(
        r=int(l_cfg["r"]),
        lora_alpha=int(l_cfg["lora_alpha"]),
        lora_dropout=float(l_cfg["lora_dropout"]),
        bias=l_cfg["bias"],
        task_type=l_cfg["task_type"],
        target_modules=list(l_cfg["target_modules"]),
    )


def load_base_model(cfg: dict[str, Any]):
    """Load Qwen2.5-3B-Instruct at pinned revision in 4-bit NF4 with SDPA."""
    from transformers import AutoModelForCausalLM

    m_cfg = cfg["model"]
    bnb_cfg = build_bnb_config(cfg)
    model = AutoModelForCausalLM.from_pretrained(
        m_cfg["model_id"],
        revision=m_cfg["revision"],
        quantization_config=bnb_cfg,
        torch_dtype=_resolve_torch_dtype(m_cfg["torch_dtype"]),
        attn_implementation=m_cfg["attn_implementation"],
        device_map="auto",
    )
    model.config.use_cache = bool(m_cfg["use_cache"])
    return model


def prepare_and_attach_lora(model: Any, cfg: dict[str, Any]):
    """Prepare quantized model for k-bit training and attach LoRA adapters."""
    from peft import get_peft_model, prepare_model_for_kbit_training

    t_cfg = cfg["training"]
    gc_kwargs = dict(t_cfg.get("gradient_checkpointing_kwargs", {"use_reentrant": False}))
    prep_sig = inspect.signature(prepare_model_for_kbit_training).parameters
    if "gradient_checkpointing_kwargs" in prep_sig:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=bool(t_cfg["gradient_checkpointing"]),
            gradient_checkpointing_kwargs=gc_kwargs,
        )
    else:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=bool(t_cfg["gradient_checkpointing"]),
        )
    model.config.use_cache = False

    lora_cfg = build_lora_config(cfg)
    peft_model = get_peft_model(model, lora_cfg)
    return peft_model


def build_sft_config(cfg: dict[str, Any], trl_compat: dict[str, str]):
    """Instantiate TRL SFTConfig using inspected parameter names."""
    from trl import SFTConfig

    t_cfg = cfg["training"]
    out_dir = str((REPO_ROOT / cfg["output_dir"]).resolve())
    kwargs: dict[str, Any] = {
        "output_dir": out_dir,
        "per_device_train_batch_size": int(t_cfg["per_device_train_batch_size"]),
        "per_device_eval_batch_size": int(t_cfg["per_device_eval_batch_size"]),
        "gradient_accumulation_steps": int(t_cfg["gradient_accumulation_steps"]),
        "num_train_epochs": float(t_cfg["num_train_epochs"]),
        "learning_rate": float(t_cfg["learning_rate"]),
        "lr_scheduler_type": t_cfg["lr_scheduler_type"],
        "warmup_ratio": float(t_cfg["warmup_ratio"]),
        "max_grad_norm": float(t_cfg["max_grad_norm"]),
        "fp16": bool(t_cfg["fp16"]),
        "bf16": bool(t_cfg["bf16"]),
        "optim": t_cfg["optim"],
        "gradient_checkpointing": bool(t_cfg["gradient_checkpointing"]),
        "gradient_checkpointing_kwargs": dict(t_cfg["gradient_checkpointing_kwargs"]),
        "packing": bool(t_cfg["packing"]),
        "completion_only_loss": bool(t_cfg["completion_only_loss"]),
        trl_compat["eval_strategy_arg"]: t_cfg["eval_strategy"],
        "save_strategy": t_cfg["save_strategy"],
        "save_total_limit": int(t_cfg["save_total_limit"]),
        "load_best_model_at_end": bool(t_cfg["load_best_model_at_end"]),
        "metric_for_best_model": t_cfg["metric_for_best_model"],
        "greater_is_better": bool(t_cfg["greater_is_better"]),
        "logging_steps": int(t_cfg["logging_steps"]),
        "report_to": t_cfg["report_to"],
        "seed": int(cfg["seed"]),
        "data_seed": int(cfg["seed"]),
        trl_compat["max_length_arg"]: int(cfg["data"]["max_length"]),
    }
    return SFTConfig(**kwargs)


def run_forward_smoke_test(model: Any, tokenizer: Any, sample_record: dict[str, Any]) -> dict[str, float]:
    """Run a single-example forward + backward loss smoke test with prompt masking."""
    import torch

    from scripts.prepare_sft_data import build_masked_labels, encode_no_special

    prompt_ids = encode_no_special(tokenizer, sample_record["prompt"])
    completion_ids = encode_no_special(tokenizer, sample_record["completion"])
    masked = build_masked_labels(prompt_ids, completion_ids)

    device = next(model.parameters()).device
    input_ids = torch.tensor([masked["input_ids"]], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    labels = torch.tensor([masked["labels"]], dtype=torch.long, device=device)

    model.train()
    model.zero_grad(set_to_none=True)
    outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
    loss = outputs.loss
    loss.backward()
    loss_val = float(loss.detach().cpu().item())
    model.zero_grad(set_to_none=True)

    return {
        "smoke_test_loss": round(loss_val, 4),
        "prompt_tokens": len(prompt_ids),
        "completion_tokens": len(completion_ids),
    }


def build_trainer(
    model: Any,
    tokenizer: Any,
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    cfg: dict[str, Any],
    trl_compat: dict[str, str],
):
    """Create TRL SFTTrainer from preprocessed prompt-completion datasets."""
    from datasets import Dataset
    from trl import SFTTrainer

    train_ds = Dataset.from_list(
        [{"prompt": r["prompt"], "completion": r["completion"]} for r in train_records]
    )
    val_ds = Dataset.from_list(
        [{"prompt": r["prompt"], "completion": r["completion"]} for r in val_records]
    )

    sft_args = build_sft_config(cfg, trl_compat)
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": sft_args,
        "train_dataset": train_ds,
        "eval_dataset": val_ds,
        trl_compat["tokenizer_arg"]: tokenizer,
    }
    
    trainer = SFTTrainer(**trainer_kwargs)

    # Restore FP32 for trainable LoRA parameters after TRL setup.
    import torch

    for name, param in trainer.model.named_parameters():
        if param.requires_grad:
            param.data = param.data.to(dtype=torch.float32)

    bad_dtypes = {
        name: str(param.dtype)
        for name, param in trainer.model.named_parameters()
        if param.requires_grad and param.dtype != torch.float32
    }

    if bad_dtypes:
        raise RuntimeError(
            f"Trainable parameters are not FP32 after trainer construction: {bad_dtypes}"
        )

    print("Verified: all trainable LoRA parameters are FP32.")
    return trainer


def save_experiment_metadata(
    cfg: dict[str, Any],
    prepared: dict[str, Any],
    trl_compat: dict[str, str],
    pkg_versions: dict[str, Any],
) -> Path:
    """Save effective config, hashes, versions, and preprocessing report to experiments/sft_v1/."""
    out_dir = REPO_ROOT / cfg["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    save_sft_artifacts(
        prepared=prepared,
        preprocessed_dir=REPO_ROOT / cfg["data"]["preprocessed_dir"],
        report_path=REPO_ROOT / cfg["data"]["preprocessing_report"],
        excluded_manifest_path=REPO_ROOT / cfg["data"]["excluded_manifest"],
    )

    (out_dir / "effective_config.json").write_text(
        json.dumps({"config": cfg, "trl_compatibility": trl_compat}, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "dataset_hashes.json").write_text(
        json.dumps(prepared["report"]["input_hashes"], indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "package_versions.json").write_text(
        json.dumps(pkg_versions, indent=2) + "\n",
        encoding="utf-8",
    )
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Schema-Align SLM SFT training harness.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument(
        "--mode",
        choices=["validate", "smoke-test", "train"],
        default="validate",
        help="Default is 'validate' (no training). 'train' also requires --confirm-train.",
    )
    parser.add_argument("--confirm-train", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    validate_training_config(cfg)
    pkg_versions = collect_package_versions()

    print("Package versions:", json.dumps(pkg_versions, indent=2))

    tokenizer = load_qwen_tokenizer(
        model_id=cfg["model"]["model_id"],
        revision=cfg["model"]["revision"],
        local_files_only=args.local_files_only,
    )
    prepared = prepare_sft_datasets(
        train_path=REPO_ROOT / cfg["data"]["train_file"],
        val_path=REPO_ROOT / cfg["data"]["val_file"],
        tokenizer=tokenizer,
        max_length=int(cfg["data"]["max_length"]),
        overlength_policy=cfg["data"]["overlength_policy"],
        checksums_path=REPO_ROOT / cfg["data"]["v1_checksums_file"],
    )

    if args.mode == "validate":
        try:
            trl_compat = inspect_trl_compatibility()
            print("TRL compatibility:", json.dumps(trl_compat, indent=2))
        except ImportError as exc:
            print(f"TRL/Transformers not installed in this environment ({exc}); skipping live TRL signature check.")
        print("Preprocessing summary:", json.dumps(prepared["report"]["splits"], indent=2))
        return

    trl_compat = inspect_trl_compatibility()
    out_dir = save_experiment_metadata(cfg, prepared, trl_compat, pkg_versions)
    model = load_base_model(cfg)
    model = prepare_and_attach_lora(model, cfg)
    model.print_trainable_parameters()

    if args.mode == "smoke-test":
        smoke_metrics = run_forward_smoke_test(model, tokenizer, prepared["train"][0])
        print("Smoke test metrics:", json.dumps(smoke_metrics, indent=2))
        return

    if args.mode == "train":
        if not args.confirm_train:
            raise SystemExit("Refusing full training without --confirm-train flag.")
        trainer = build_trainer(
            model=model,
            tokenizer=tokenizer,
            train_records=prepared["train"],
            val_records=prepared["val"],
            cfg=cfg,
            trl_compat=trl_compat,
        )
        train_result = trainer.train()
        val_metrics = trainer.evaluate()

        adapter_dir = out_dir / "adapter"
        trainer.save_model(str(adapter_dir))
        tokenizer.save_pretrained(str(adapter_dir))
        trainer.save_state()

        (out_dir / "training_logs.json").write_text(
            json.dumps(trainer.state.log_history, indent=2) + "\n", encoding="utf-8"
        )
        (out_dir / "val_metrics.json").write_text(
            json.dumps({"train_metrics": train_result.metrics, "val_metrics": val_metrics}, indent=2) + "\n",
            encoding="utf-8",
        )
        print("Training complete. Validation metrics:", json.dumps(val_metrics, indent=2))


if __name__ == "__main__":
    main()
