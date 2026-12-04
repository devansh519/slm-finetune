"""Regression and unit tests for SFT preprocessing and configuration."""

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.prepare_sft_data as sft_data  # noqa: E402
import training.sft_train as sft_train  # noqa: E402


class MockQwenTokenizer:
    """Minimal deterministic tokenizer simulating Qwen2.5 ChatML behavior."""

    eos_token = "<|im_end|>"
    eos_token_id = 151645
    pad_token = "<|endoftext|>"
    pad_token_id = 151643
    bos_token = None
    bos_token_id = None

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {
            self.pad_token: self.pad_token_id,
            "<|im_start|>": 151644,
            self.eos_token: self.eos_token_id,
        }
        self._id_to_tok: dict[int, str] = {v: k for k, v in self._vocab.items()}
        self._next_id = 100

    def _tok_for(self, piece: str) -> int:
        if piece not in self._vocab:
            tid = self._next_id
            self._next_id += 1
            self._vocab[piece] = tid
            self._id_to_tok[tid] = piece
        return self._vocab[piece]

    def apply_chat_template(
        self,
        messages: list[dict],
        tokenize: bool = False,
        add_generation_prompt: bool = False,
    ):
        parts = []
        for m in messages:
            parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        rendered = "".join(parts)
        if tokenize:
            return self.encode(rendered, add_special_tokens=False)
        return rendered

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        tokens: list[int] = []
        i = 0
        specials = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "\n"]
        while i < len(text):
            matched = False
            for sp in specials:
                if text.startswith(sp, i):
                    tokens.append(self._tok_for(sp))
                    i += len(sp)
                    matched = True
                    break
            if not matched:
                tokens.append(self._tok_for(text[i]))
                i += 1
        return tokens

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        specials = {self.pad_token_id, 151644, self.eos_token_id}
        out = []
        for tid in token_ids:
            if skip_special_tokens and tid in specials:
                continue
            out.append(self._id_to_tok[tid])
        return "".join(out)


def _sample_row(city: str = "Tokyo") -> dict:
    return {
        "messages": [
            {
                "role": "system",
                "content": "You are a precise tool-calling assistant.",
            },
            {
                "role": "user",
                "content": f"What's the weather like in {city}?",
            },
            {
                "role": "assistant",
                "content": json.dumps(
                    {"tool": "get_weather", "parameters": {"location": city}},
                    ensure_ascii=False,
                ),
            },
        ]
    }


def test_prompt_completion_formatting_and_loss_masking():
    tok = MockQwenTokenizer()
    row = _sample_row("Tokyo")

    formatted = sft_data.format_prompt_completion(row, tok)
    assert formatted["prompt"] == (
        "<|im_start|>system\nYou are a precise tool-calling assistant.<|im_end|>\n"
        "<|im_start|>user\nWhat's the weather like in Tokyo?<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    assert formatted["completion"] == (
        '{"tool": "get_weather", "parameters": {"location": "Tokyo"}}<|im_end|>\n'
    )

    masked = sft_data.build_masked_labels(
        formatted["_prompt_ids"], formatted["_completion_ids"]
    )
    p_len = formatted["prompt_tokens"]
    c_len = formatted["completion_tokens"]

    # Prompt tokens masked with -100
    assert masked["labels"][:p_len] == [-100] * p_len
    # Completion tokens included in loss (none masked)
    assert masked["labels"][p_len:] == formatted["_completion_ids"]
    assert len(masked["labels"][p_len:]) == c_len
    assert -100 not in masked["labels"][p_len:]

    # EOS token included in completion target, PAD remains distinct
    assert tok.eos_token_id in masked["labels"][p_len:]
    assert tok.pad_token != tok.eos_token
    assert tok.pad_token_id != tok.eos_token_id

    # Decoded active labels preserve full non-truncated JSON + EOS
    active_ids = [tid for tid in masked["labels"] if tid != -100]
    decoded_with_eos = tok.decode(active_ids, skip_special_tokens=False)
    assert decoded_with_eos == formatted["completion"]
    decoded_json = tok.decode(active_ids, skip_special_tokens=True).strip()
    parsed = json.loads(decoded_json)
    assert parsed == {"tool": "get_weather", "parameters": {"location": "Tokyo"}}


def test_real_qwen_tokenizer_chat_template_and_boundaries():
    """Verify exact cached Qwen2.5-3B-Instruct tokenizer behavior (offline)."""
    tok = sft_data.load_qwen_tokenizer(local_files_only=True)
    sft_data.verify_tokenizer_invariants(tok)

    assert tok.eos_token == "<|im_end|>"
    assert tok.eos_token_id == 151645
    assert tok.pad_token == "<|endoftext|>"
    assert tok.pad_token_id == 151643
    assert tok.pad_token_id != tok.eos_token_id

    row = _sample_row("Berlin")
    formatted = sft_data.format_prompt_completion(row, tok)
    full_text = tok.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=False)
    assert full_text == formatted["prompt"] + formatted["completion"]

    full_ids = sft_data.encode_no_special(tok, full_text)
    assert full_ids == formatted["_prompt_ids"] + formatted["_completion_ids"]
    assert tok.eos_token_id in formatted["_completion_ids"]


def test_boundary_mismatch_raises_error():
    class BadBoundaryTokenizer(MockQwenTokenizer):
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            # Inject a different tokenization when prompt and completion are concatenated
            if "<|im_start|>assistant\n{" in text:
                return [1, 2, 3]
            return super().encode(text, add_special_tokens=add_special_tokens)

    tok = BadBoundaryTokenizer()
    with pytest.raises(sft_data.BoundaryMismatchError):
        sft_data.format_prompt_completion(_sample_row("Paris"), tok)


def test_overlength_fails_by_default_and_logs_when_excluded(tmp_path):
    tok = MockQwenTokenizer()
    short_row = _sample_row("Oslo")
    long_row = _sample_row("A" * 300)

    train_path = tmp_path / "train_sample.jsonl"
    val_path = tmp_path / "val_sample.jsonl"
    train_path.write_text(
        json.dumps(short_row) + "\n" + json.dumps(long_row) + "\n", encoding="utf-8"
    )
    val_path.write_text(json.dumps(short_row) + "\n", encoding="utf-8")

    short_len = sft_data.format_prompt_completion(short_row, tok)["total_tokens"]
    long_len = sft_data.format_prompt_completion(long_row, tok)["total_tokens"]
    max_len = short_len + 10
    assert long_len > max_len

    # Default policy='fail' must fail loudly with fingerprint & token count
    with pytest.raises(sft_data.OverlengthExampleError) as exc_info:
        sft_data.prepare_sft_datasets(
            train_path, val_path, tok, max_length=max_len, overlength_policy="fail"
        )
    msg = str(exc_info.value)
    assert sft_data.row_fingerprint(long_row) in msg
    assert str(long_len) in msg

    # Explicit policy='exclude' records excluded row fingerprint and reason
    prepared = sft_data.prepare_sft_datasets(
        train_path, val_path, tok, max_length=max_len, overlength_policy="exclude"
    )
    assert len(prepared["train"]) == 1
    assert len(prepared["val"]) == 1
    assert len(prepared["excluded"]) == 1
    exc_rec = prepared["excluded"][0]
    assert exc_rec["fingerprint"] == sft_data.row_fingerprint(long_row)
    assert exc_rec["total_tokens"] == long_len
    assert exc_rec["max_length"] == max_len
    assert "exceeds" in exc_rec["reason"] or ">" in exc_rec["reason"]


def test_test_dataset_never_accessed_in_preprocessing_or_training(tmp_path):
    tok = MockQwenTokenizer()
    test_path = tmp_path / "test.jsonl"
    test_path.write_text(json.dumps(_sample_row("Rome")) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Refusing to access test split"):
        sft_data.preprocess_split(test_path, "test", tok)

    with pytest.raises(ValueError, match="Refusing to access test split"):
        sft_data.prepare_sft_datasets(test_path, tmp_path / "val.jsonl", tok)

    # Static check: prepare_sft_data.py and sft_train.py must not reference frozen test.jsonl
    prep_src = (REPO_ROOT / "scripts" / "prepare_sft_data.py").read_text(encoding="utf-8")
    train_src = (REPO_ROOT / "training" / "sft_train.py").read_text(encoding="utf-8")
    assert "dataset/test.jsonl" not in prep_src
    assert "dataset/test.jsonl" not in train_src


def test_trl_compatibility_inspector():
    class ModernSFTConfig:
        def __init__(self, completion_only_loss=True, max_length=2048, eval_strategy="epoch", packing=False):
            pass

    class ModernSFTTrainer:
        def __init__(self, model=None, args=None, train_dataset=None, eval_dataset=None, processing_class=None):
            pass

    compat = sft_train.inspect_trl_compatibility(ModernSFTConfig, ModernSFTTrainer)
    assert compat["max_length_arg"] == "max_length"
    assert compat["tokenizer_arg"] == "processing_class"
    assert compat["eval_strategy_arg"] == "eval_strategy"

    class LegacySFTConfig:
        def __init__(self, completion_only_loss=True, max_seq_length=2048, evaluation_strategy="epoch"):
            pass

    class LegacySFTTrainer:
        def __init__(self, model=None, args=None, train_dataset=None, eval_dataset=None, tokenizer=None):
            pass

    compat_leg = sft_train.inspect_trl_compatibility(LegacySFTConfig, LegacySFTTrainer)
    assert compat_leg["max_length_arg"] == "max_seq_length"
    assert compat_leg["tokenizer_arg"] == "tokenizer"
    assert compat_leg["eval_strategy_arg"] == "evaluation_strategy"

    class UnsupportedSFTConfig:
        def __init__(self, max_length=2048, eval_strategy="epoch"):
            pass

    with pytest.raises(RuntimeError, match="completion_only_loss"):
        sft_train.inspect_trl_compatibility(UnsupportedSFTConfig, ModernSFTTrainer)


def test_sft_yaml_config_passes_validation():
    cfg = sft_data.load_yaml_config(REPO_ROOT / "training" / "sft_config.yaml")
    sft_train.validate_training_config(cfg)

    assert cfg["seed"] == 42
    assert cfg["model"]["model_id"] == "Qwen/Qwen2.5-3B-Instruct"
    assert cfg["model"]["revision"] == "aa8e72537993ba99e69dfaafa59ed015b17504d1"
    assert cfg["data"]["max_length"] == 2304
    assert cfg["training"]["fp16"] is True
    assert cfg["training"]["bf16"] is False
    assert cfg["training"]["completion_only_loss"] is True
    assert cfg["training"]["load_best_model_at_end"] is True
