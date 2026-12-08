"""Unit and preflight tests for TRL 0.29.1 DPO training harness and config."""

import copy
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import training.dpo_train as dpo_train  # noqa: E402
from scripts.prepare_sft_data import load_yaml_config  # noqa: E402


def test_dpo_yaml_config_passes_validation_and_enforces_invariants():
    cfg = load_yaml_config(dpo_train.DEFAULT_DPO_CONFIG_PATH)
    dpo_train.validate_dpo_config(cfg)
    assert cfg["dpo_adapters"]["ref_policy_mode"] == "trl_native_peft_ref"
    assert cfg["dpo_adapters"]["policy_adapter_name"] == "default"
    assert cfg["dpo_adapters"]["ref_adapter_name"] == "ref"
    assert cfg["training"]["precompute_ref_log_probs"] is False

    bad_bf16 = copy.deepcopy(cfg)
    bad_bf16["training"]["bf16"] = True
    with pytest.raises(ValueError, match="bf16 must be False"):
        dpo_train.validate_dpo_config(bad_bf16)

    bad_mode = copy.deepcopy(cfg)
    bad_mode["dpo_adapters"]["ref_policy_mode"] = "dual_adapter"
    with pytest.raises(ValueError, match="trl_native_peft_ref"):
        dpo_train.validate_dpo_config(bad_mode)

    bad_names = copy.deepcopy(cfg)
    bad_names["dpo_adapters"]["ref_adapter_name"] = "reference"
    with pytest.raises(ValueError, match="policy='default' and ref='ref'"):
        dpo_train.validate_dpo_config(bad_names)

    bad_path = copy.deepcopy(cfg)
    bad_path["data"]["eval_file"] = "experiments/v1/dataset/test.jsonl"
    with pytest.raises(ValueError, match="Disallowed eval_file"):
        dpo_train.validate_dpo_config(bad_path)


def test_load_and_verify_finalized_dpo_datasets():
    cfg = load_yaml_config(dpo_train.DEFAULT_DPO_CONFIG_PATH)
    res = dpo_train.load_and_verify_dpo_datasets(cfg, local_files_only=True)
    assert len(res["train"]) == 349
    assert len(res["eval"]) == 38
    assert res["max_observed_total_tokens"] == 1387
    assert res["hashes"]["dpo_pairs_eval"] == "5d111848f1472df5f66c6ad1480b20a0d0ac0866af751048d9decd810ab931dc"


def test_chatml_prompt_and_token_guards():
    from scripts.prepare_sft_data import load_qwen_tokenizer

    tok = load_qwen_tokenizer(local_files_only=True)
    good_prompt = (
        "<|im_start|>system\nSys<|im_end|>\n"
        "<|im_start|>user\nHi<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    info = dpo_train.verify_chatml_prompt_and_tokens(good_prompt, '{"a": 1}', '{"a": 2}', tok)
    assert info["prompt_tokens"] > 0 and info["total_tokens"] <= 2304

    with pytest.raises(ValueError, match="double-templated"):
        dpo_train.verify_chatml_prompt_and_tokens(good_prompt + good_prompt, "{}", "{}", tok)

    with pytest.raises(ValueError, match="pre-embed"):
        dpo_train.verify_chatml_prompt_and_tokens(good_prompt, "{}<|im_end|>", "{}", tok)


def test_inspect_dpo_trl_0_29_compatibility_and_build_config(monkeypatch):
    class TRL029DPOConfig:
        def __init__(
            self,
            output_dir,
            per_device_train_batch_size,
            per_device_eval_batch_size,
            gradient_accumulation_steps,
            num_train_epochs,
            learning_rate,
            lr_scheduler_type,
            warmup_ratio,
            max_grad_norm,
            fp16,
            bf16,
            optim,
            gradient_checkpointing,
            gradient_checkpointing_kwargs,
            logging_steps,
            report_to,
            seed,
            data_seed,
            max_length,
            remove_unused_columns,
            eval_strategy,
            eval_steps,
            save_strategy,
            save_steps,
            save_total_limit,
            load_best_model_at_end,
            metric_for_best_model,
            greater_is_better,
            beta,
            loss_type,
            precompute_ref_log_probs,
            **extra,
        ):
            self.captured = {
                "output_dir": output_dir,
                "warmup_ratio": warmup_ratio,
                "max_length": max_length,
                "beta": beta,
                "loss_type": loss_type,
                "precompute_ref_log_probs": precompute_ref_log_probs,
                "extra": extra,
            }

    class TRL029DPOTrainer:
        def __init__(self, model, ref_model, args, train_dataset, eval_dataset, processing_class):
            # Mimics TRL 0.29.1 native ref adapter copy + bfloat16 quantized cast
            if ref_model is None:
                model.add_adapter("ref", model.peft_config["default"])
                model.lora_A["ref"].weight.data.copy_(model.lora_A["default"].weight.data)
                for n, p in model.named_parameters():
                    if p.requires_grad:
                        p.data = p.data.to(torch.bfloat16)

    compat = dpo_train.inspect_dpo_trl_compatibility(TRL029DPOConfig, TRL029DPOTrainer)
    assert compat["has_model_adapter_name_arg"] is False
    assert compat["has_ref_adapter_name_arg"] is False
    assert compat["has_native_peft_ref_creation"] is True
    assert compat["has_quantized_bf16_cast"] is True
    assert compat["tokenizer_arg"] == "processing_class"

    fake_trl = SimpleNamespace(DPOConfig=TRL029DPOConfig, DPOTrainer=TRL029DPOTrainer)
    monkeypatch.setitem(sys.modules, "trl", fake_trl)

    cfg = load_yaml_config(dpo_train.DEFAULT_DPO_CONFIG_PATH)
    built = dpo_train.build_dpo_config(cfg, compat, num_train_examples=349)
    assert "model_adapter_name" not in built.captured["extra"]
    assert "ref_adapter_name" not in built.captured["extra"]
    assert built.captured["beta"] == 0.1
    assert built.captured["loss_type"] == "sigmoid"
    assert built.captured["precompute_ref_log_probs"] is False
    assert built.captured["max_length"] == 2304


class _MockTRL029PeftModel(nn.Module):
    def __init__(self, corrupt_ref_to_base: bool = False):
        super().__init__()
        self.base_proj = nn.Linear(4, 4, bias=False)
        self.base_proj.weight.requires_grad = False
        self.peft_config = {"default": object()}
        self.active_adapter = "default"
        self._disabled = False
        self.corrupt_ref_to_base = corrupt_ref_to_base
        self.lora_A = nn.ModuleDict({
            "default": nn.Linear(4, 2, bias=False).to(torch.float32),
        })

    def add_adapter(self, name: str, cfg: object):
        self.peft_config[name] = cfg
        self.lora_A[name] = nn.Linear(4, 2, bias=False).to(torch.float32)

    def set_adapter(self, name: str):
        self.active_adapter = name

    @contextmanager
    def disable_adapter(self):
        prev = self._disabled
        self._disabled = True
        try:
            yield
        finally:
            self._disabled = prev

    def forward(self, input_ids, attention_mask=None):
        seq = input_ids.shape[1]
        if self._disabled or (self.corrupt_ref_to_base and self.active_adapter == "ref"):
            logits = torch.zeros((1, seq, 8), dtype=torch.float32)
        else:
            w = self.lora_A[self.active_adapter].weight
            # Deterministic differentiable logit value dependent on adapter weights
            scale = w.float().sum()
            logits = torch.ones((1, seq, 8), dtype=torch.float32) * 2.5 + 0.01 * scale
        return SimpleNamespace(logits=logits)


def test_trl_ref_adapter_parity_and_smoke_test_post_step_update(monkeypatch):
    class MockTok:
        def __call__(self, text, return_tensors="pt", add_special_tokens=False):
            return {"input_ids": torch.tensor([[1, 2, 3]]), "attention_mask": torch.tensor([[1, 1, 1]])}

    class FakeDPOConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakeDPOTrainer:
        def __init__(self, model, ref_model, args, train_dataset, eval_dataset, processing_class):
            assert ref_model is None
            self.model = model
            model.add_adapter("ref", model.peft_config["default"])
            model.lora_A["ref"].weight.data.copy_(model.lora_A["default"].weight.data)
            # Simulate TRL 0.29.1 bfloat16 cast on quantized trainable params
            for n, p in model.named_parameters():
                if p.requires_grad:
                    p.data = p.data.to(torch.bfloat16)

        def train(self):
            # Simulate 1 optimizer update modifying only "default"
            with torch.no_grad():
                self.model.lora_A["default"].weight.add_(0.05)
            return SimpleNamespace(training_loss=0.6931)

    fake_datasets = SimpleNamespace(Dataset=SimpleNamespace(from_list=lambda rows: rows))
    fake_trl = SimpleNamespace(DPOConfig=FakeDPOConfig, DPOTrainer=FakeDPOTrainer)
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)
    monkeypatch.setitem(sys.modules, "trl", fake_trl)

    cfg = load_yaml_config(dpo_train.DEFAULT_DPO_CONFIG_PATH)
    compat = {
        "eval_strategy_arg": "eval_strategy",
        "tokenizer_arg": "processing_class",
        "has_beta": True,
        "has_loss_type": True,
        "has_precompute_ref_log_probs": True,
        "has_warmup_ratio": True,
    }
    model = _MockTRL029PeftModel()
    sft_snapshot = dpo_train.snapshot_adapter_weights(model, "default")
    dpo_data = {
        "train": [{"prompt": "p0", "chosen": "c0", "rejected": "r0"}, {"prompt": "p1", "chosen": "c1", "rejected": "r1"}],
        "eval": [{"prompt": "e0", "chosen": "c0", "rejected": "r0"}, {"prompt": "e1", "chosen": "c1", "rejected": "r1"}],
    }

    metrics = dpo_train.run_dpo_smoke_test(model, MockTok(), dpo_data, cfg, compat, sft_snapshot=sft_snapshot)
    assert metrics["dtype_report"]["raw_policy_dtypes_after_trl_init"] == ["torch.bfloat16"]
    assert metrics["dtype_report"]["restored_policy_dtype"] == "torch.float32"
    assert metrics["step0_parity"]["default_vs_sft_weight_max_diff"] == 0.0
    assert metrics["step0_parity"]["ref_vs_default_weight_max_diff"] == 0.0
    assert metrics["step0_parity"]["step0_default_vs_ref_logits_max_diff"] == 0.0
    assert metrics["step0_parity"]["step0_ref_vs_untrained_base_logits_max_diff"] > 1.0
    assert metrics["post_step_policy_max_weight_delta"] > 0.04
    assert metrics["post_step_ref_max_weight_delta"] == 0.0

    # Verify corrupt reference matching disabled base triggers assertion
    bad_model = _MockTRL029PeftModel(corrupt_ref_to_base=True)
    bad_model.add_adapter("ref", bad_model.peft_config["default"])
    bad_model.lora_A["ref"].weight.data.copy_(bad_model.lora_A["default"].weight.data)
    dpo_train.inspect_and_restore_t4_adapter_dtypes(bad_model)
    with pytest.raises(AssertionError, match="logit mismatch"):
        dpo_train.verify_trl_ref_adapter_parity(bad_model, MockTok(), dpo_data["train"][0])


def test_cli_train_requires_confirm_train_flag(monkeypatch):
    cfg = load_yaml_config(dpo_train.DEFAULT_DPO_CONFIG_PATH)
    monkeypatch.setattr(dpo_train, "inspect_dpo_trl_compatibility", lambda: {"has_native_peft_ref_creation": True})
    monkeypatch.setattr(dpo_train, "load_sft_policy_model", lambda c: (object(), {}))
    monkeypatch.setattr(
        dpo_train,
        "load_and_verify_dpo_datasets",
        lambda c, tokenizer=None, local_files_only=True: {"train": [], "eval": [], "max_observed_total_tokens": 100},
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["dpo_train.py", "--mode", "train", "--local-files-only"],
    )
    with pytest.raises(SystemExit, match="--confirm-train"):
        dpo_train.main()
    assert cfg["training"]["learning_rate"] == 1e-5


def test_smoke_test_warmup_override_and_optimizer_grad_flow(monkeypatch):
    class MockTok:
        def __call__(self, text, return_tensors="pt", add_special_tokens=False):
            return {"input_ids": torch.tensor([[1, 2, 3]]), "attention_mask": torch.tensor([[1, 1, 1]])}

    class FakeConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            for k, v in kwargs.items():
                setattr(self, k, v)

    class RealOptimTrainer:
        def __init__(self, model, ref_model, args, train_dataset, eval_dataset, processing_class):
            assert ref_model is None
            self.model = model
            self.args = args
            self.state = SimpleNamespace(global_step=0)
            self.optimizer = None
            model.add_adapter("ref", model.peft_config["default"])
            model.lora_A["ref"].weight.data.copy_(model.lora_A["default"].weight.data)
            for _, p in model.named_parameters():
                if p.requires_grad:
                    p.data = p.data.to(torch.bfloat16)

        def create_optimizer(self):
            params = [p for p in self.model.parameters() if p.requires_grad]
            self.optimizer = torch.optim.AdamW(params, lr=self.args.learning_rate)
            return self.optimizer

        def training_step(self, model, inputs):
            model.train()
            out = model(inputs["input_ids"]).logits
            loss = (out - 1.0).pow(2).mean()
            loss.backward()
            return loss.detach()

        def train(self):
            assert getattr(self.args, "warmup_ratio", 0.0) == 0.0
            assert getattr(self.args, "warmup_steps", 0) == 0
            self.create_optimizer()
            # Mimic Hugging Face warmup schedule (Step 0 LR is 0 if num_warmup_steps >= 1)
            num_warmup = int(math.ceil(1 * getattr(self.args, "warmup_ratio", 0.0)))
            sched = torch.optim.lr_scheduler.LambdaLR(
                self.optimizer,
                lambda step: 0.0 if (num_warmup > 0 and step < num_warmup) else 1.0,
            )
            self.optimizer.zero_grad(set_to_none=True)
            loss = self.training_step(self.model, {"input_ids": torch.tensor([[1, 2, 3]])})
            self.optimizer.step()
            sched.step()
            self.state.global_step = 1
            return SimpleNamespace(training_loss=float(loss.item()))

    import math

    fake_datasets = SimpleNamespace(Dataset=SimpleNamespace(from_list=lambda rows: rows))
    fake_trl = SimpleNamespace(DPOConfig=FakeConfig, DPOTrainer=RealOptimTrainer)
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)
    monkeypatch.setitem(sys.modules, "trl", fake_trl)

    cfg = load_yaml_config(dpo_train.DEFAULT_DPO_CONFIG_PATH)
    compat_ratio = {
        "eval_strategy_arg": "eval_strategy",
        "tokenizer_arg": "processing_class",
        "has_beta": True,
        "has_loss_type": True,
        "has_precompute_ref_log_probs": True,
        "has_warmup_ratio": True,
    }
    smoke_cfg_ratio = dpo_train.build_dpo_config(
        cfg, compat_ratio, num_train_examples=2, max_steps=1, grad_accum_override=1, warmup_ratio_override=0.0
    )
    assert smoke_cfg_ratio.warmup_ratio == 0.0

    compat_steps = dict(compat_ratio, has_warmup_ratio=False)
    smoke_cfg_steps = dpo_train.build_dpo_config(
        cfg, compat_steps, num_train_examples=2, max_steps=1, grad_accum_override=1, warmup_ratio_override=0.0
    )
    assert smoke_cfg_steps.warmup_steps == 0

    model = _MockTRL029PeftModel()
    sft_snapshot = dpo_train.snapshot_adapter_weights(model, "default")
    dpo_data = {
        "train": [{"prompt": "p0", "chosen": "c0", "rejected": "r0"}, {"prompt": "p1", "chosen": "c1", "rejected": "r1"}],
        "eval": [{"prompt": "e0", "chosen": "c0", "rejected": "r0"}, {"prompt": "e1", "chosen": "c1", "rejected": "r1"}],
    }
    metrics = dpo_train.run_dpo_smoke_test(model, MockTok(), dpo_data, cfg, compat_ratio, sft_snapshot=sft_snapshot)
    diag = metrics["smoke_diagnostics"]
    assert diag["policy_param_ids_missing"] == 0
    assert diag["ref_or_base_param_ids_in_optimizer"] == 0
    assert diag["policy_grad_present_count"] == 1
    assert diag["policy_grad_nonzero_count"] == 1
    assert diag["ref_grad_present_count"] == 0
    assert diag["all_grads_finite"] is True
    assert diag["policy_grad_norm_unscaled"] > 0.0
    assert diag["optimizer_lr_at_step"] == pytest.approx(1e-5)
    assert diag["raw_optimizer_step_invocations"] == 1
    assert metrics["post_step_policy_max_weight_delta"] > 0.0
    assert metrics["post_step_ref_max_weight_delta"] == 0.0
