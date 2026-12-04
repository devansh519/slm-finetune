"""
prepare_sft_data.py
===================
Deterministic prompt-completion preprocessing and validation for Schema-Align SLM SFT.

Reads ONLY the frozen V1 train and validation splits:
    experiments/v1/dataset/train.jsonl
    experiments/v1/dataset/val.jsonl

Never reads test.jsonl, never modifies experiments/v1/, and never silently truncates
or discards overlength examples.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "training" / "sft_config.yaml"
DEFAULT_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
DEFAULT_MODEL_REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
DEFAULT_MAX_LENGTH = 2304
EXPECTED_EOS_TOKEN = "<|im_end|>"
EXPECTED_PAD_TOKEN = "<|endoftext|>"


class OverlengthExampleError(ValueError):
    """Raised when an example exceeds max_length and overlength_policy == 'fail'."""


class BoundaryMismatchError(ValueError):
    """Raised when prompt + completion diverges from full chat-template tokenization."""


def guard_not_test_path(path: str | Path) -> Path:
    """Reject any attempt to read test.jsonl during SFT preprocessing."""
    p = Path(path)
    if p.name.lower() == "test.jsonl":
        raise ValueError(
            f"Refusing to access test split in SFT preprocessing: {p}"
        )
    return p


def row_fingerprint(row: dict[str, Any]) -> str:
    """Return a deterministic SHA-256 fingerprint for a dataset row."""
    canonical = json.dumps(row, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest for a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_v1_dataset_hashes(
    train_path: Path,
    val_path: Path,
    checksums_path: Path | None = None,
) -> dict[str, str]:
    """Verify train/val SHA-256 hashes against experiments/v1/checksums.sha256."""
    train_path = guard_not_test_path(train_path)
    val_path = guard_not_test_path(val_path)

    actual = {
        "train": sha256_file(train_path),
        "val": sha256_file(val_path),
    }

    if checksums_path is not None and checksums_path.exists():
        expected_map: dict[str, str] = {}
        for line in checksums_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or "  " not in line:
                continue
            digest, rel_path = line.split("  ", 1)
            expected_map[rel_path.replace("\\", "/")] = digest

        for split_name, path in [("train", train_path), ("val", val_path)]:
            try:
                rel = path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
            except ValueError:
                rel = path.as_posix()
            if rel in expected_map and expected_map[rel] != actual[split_name]:
                raise ValueError(
                    f"Checksum mismatch for {rel}: expected {expected_map[rel]}, got {actual[split_name]}"
                )
    return actual


class LocalQwenTokenizerAdapter:
    """
    Lightweight tokenizer adapter using `tokenizers` + `jinja2` + HF metadata.
    Used automatically on dev environments where `transformers` is not installed.
    """

    def __init__(self, tokenizer_json_path: Path, tokenizer_config_path: Path) -> None:
        from jinja2 import Environment
        from tokenizers import Tokenizer

        self._tok = Tokenizer.from_file(str(tokenizer_json_path))
        cfg = json.loads(tokenizer_config_path.read_text(encoding="utf-8"))

        self.eos_token: str = cfg["eos_token"]
        self.pad_token: str = cfg["pad_token"]
        self.bos_token: str | None = cfg.get("bos_token")

        self.eos_token_id: int | None = self._tok.token_to_id(self.eos_token)
        self.pad_token_id: int | None = self._tok.token_to_id(self.pad_token)
        self.bos_token_id: int | None = (
            self._tok.token_to_id(self.bos_token) if self.bos_token else None
        )

        env = Environment(trim_blocks=False, lstrip_blocks=False)
        env.policies["json.dumps_kwargs"] = {"ensure_ascii": False}
        self._template = env.from_string(cfg["chat_template"])

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        tokenize: bool = False,
        add_generation_prompt: bool = False,
    ) -> str | list[int]:
        rendered = self._template.render(
            messages=messages,
            tools=None,
            add_generation_prompt=add_generation_prompt,
        )
        if tokenize:
            return self.encode(rendered, add_special_tokens=False)
        return rendered

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(self._tok.encode(text, add_special_tokens=add_special_tokens).ids)

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        return self._tok.decode(list(token_ids), skip_special_tokens=skip_special_tokens)

    def __call__(
        self,
        text: str,
        add_special_tokens: bool = False,
    ) -> dict[str, list[int]]:
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


def load_qwen_tokenizer(
    model_id: str = DEFAULT_MODEL_ID,
    revision: str = DEFAULT_MODEL_REVISION,
    local_files_only: bool = False,
) -> Any:
    """Load the exact Qwen2.5-3B-Instruct tokenizer at the pinned revision."""
    try:
        from transformers import AutoTokenizer

        try:
            tok = AutoTokenizer.from_pretrained(
                model_id,
                revision=revision,
                use_fast=True,
                local_files_only=local_files_only,
            )
        except Exception:
            if local_files_only:
                raise
            tok = AutoTokenizer.from_pretrained(
                model_id,
                revision=revision,
                use_fast=True,
                local_files_only=True,
            )
    except ImportError:
        from huggingface_hub import hf_hub_download

        def _fetch(filename: str) -> Path:
            try:
                return Path(
                    hf_hub_download(
                        repo_id=model_id,
                        filename=filename,
                        revision=revision,
                        local_files_only=local_files_only,
                    )
                )
            except Exception:
                if local_files_only:
                    raise
                return Path(
                    hf_hub_download(
                        repo_id=model_id,
                        filename=filename,
                        revision=revision,
                        local_files_only=True,
                    )
                )

        tok = LocalQwenTokenizerAdapter(
            tokenizer_json_path=_fetch("tokenizer.json"),
            tokenizer_config_path=_fetch("tokenizer_config.json"),
        )

    verify_tokenizer_invariants(tok)
    return tok


def verify_tokenizer_invariants(tokenizer: Any) -> None:
    """Ensure Qwen EOS and PAD tokens exist and remain distinct."""
    if getattr(tokenizer, "eos_token", None) != EXPECTED_EOS_TOKEN:
        raise ValueError(
            f"Expected eos_token={EXPECTED_EOS_TOKEN!r}, got {getattr(tokenizer, 'eos_token', None)!r}"
        )
    if getattr(tokenizer, "pad_token", None) != EXPECTED_PAD_TOKEN:
        raise ValueError(
            f"Expected pad_token={EXPECTED_PAD_TOKEN!r}, got {getattr(tokenizer, 'pad_token', None)!r}"
        )
    if tokenizer.eos_token_id is None or tokenizer.pad_token_id is None:
        raise ValueError("Tokenizer eos_token_id and pad_token_id must not be None.")
    if tokenizer.pad_token == tokenizer.eos_token or tokenizer.pad_token_id == tokenizer.eos_token_id:
        raise ValueError(
            f"pad_token ({tokenizer.pad_token_id}) must remain distinct from eos_token ({tokenizer.eos_token_id})."
        )


def encode_no_special(tokenizer: Any, text: str) -> list[int]:
    """Tokenize text without injecting extra special tokens."""
    return list(tokenizer.encode(text, add_special_tokens=False))


def build_masked_labels(prompt_ids: list[int], completion_ids: list[int]) -> dict[str, list[int]]:
    """Construct input_ids and labels masking prompt tokens (-100) while keeping completion + EOS."""
    input_ids = list(prompt_ids) + list(completion_ids)
    labels = [-100] * len(prompt_ids) + list(completion_ids)
    return {"input_ids": input_ids, "labels": labels}


def format_prompt_completion(
    row: dict[str, Any],
    tokenizer: Any,
) -> dict[str, Any]:
    """
    Convert a conversational row into verified prompt-completion strings and token counts.
    """
    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) < 3:
        raise ValueError("Row must contain a 'messages' list with at least 3 turns.")
    if messages[-1].get("role") != "assistant":
        raise ValueError(f"Last message role must be 'assistant', got {messages[-1].get('role')!r}")

    assistant_content = messages[-1].get("content", "")
    try:
        parsed_json = json.loads(assistant_content)
        if not isinstance(parsed_json, dict):
            raise ValueError("Assistant JSON output must be a JSON object.")
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid assistant JSON content: {exc}") from exc

    prompt = tokenizer.apply_chat_template(
        messages[:-1],
        tokenize=False,
        add_generation_prompt=True,
    )
    completion = assistant_content + tokenizer.eos_token + "\n"
    full_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )

    if full_text != prompt + completion:
        raise BoundaryMismatchError(
            "Formatted prompt + completion does not match full chat template rendering."
        )

    prompt_ids = encode_no_special(tokenizer, prompt)
    completion_ids = encode_no_special(tokenizer, completion)
    full_ids = encode_no_special(tokenizer, full_text)

    if full_ids != prompt_ids + completion_ids:
        raise BoundaryMismatchError(
            f"BPE boundary mismatch: len(full)={len(full_ids)} vs "
            f"len(prompt)+len(completion)={len(prompt_ids) + len(completion_ids)}"
        )

    if tokenizer.eos_token_id not in completion_ids:
        raise ValueError("EOS token id is missing from completion tokens.")

    return {
        "prompt": prompt,
        "completion": completion,
        "prompt_tokens": len(prompt_ids),
        "completion_tokens": len(completion_ids),
        "total_tokens": len(full_ids),
        "fingerprint": row_fingerprint(row),
        "_prompt_ids": prompt_ids,
        "_completion_ids": completion_ids,
    }


def _percentile(sorted_vals: list[int], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return float(sorted_vals[int(k)])
    return sorted_vals[lo] * (hi - k) + sorted_vals[hi] * (k - lo)


def _summarize_lengths(values: list[int]) -> dict[str, Any]:
    s = sorted(values)
    return {
        "count": len(s),
        "min": s[0] if s else 0,
        "mean": round(statistics.mean(s), 2) if s else 0.0,
        "median": round(statistics.median(s), 1) if s else 0.0,
        "p90": round(_percentile(s, 90), 1),
        "p95": round(_percentile(s, 95), 1),
        "p99": round(_percentile(s, 99), 1),
        "max": s[-1] if s else 0,
    }


def preprocess_split(
    input_path: str | Path,
    split_name: str,
    tokenizer: Any,
    max_length: int = DEFAULT_MAX_LENGTH,
    overlength_policy: str = "fail",
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """
    Preprocess one JSONL split into prompt-completion records without truncation.
    """
    path = guard_not_test_path(input_path)
    if overlength_policy not in {"fail", "exclude"}:
        raise ValueError(f"Unsupported overlength_policy: {overlength_policy!r}")

    records: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    prompt_lens: list[int] = []
    completion_lens: list[int] = []
    total_lens: list[int] = []
    decoded_checks: list[dict[str, Any]] = []

    raw_lines = [
        line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    for idx, line in enumerate(raw_lines):
        row = json.loads(line)
        formatted = format_prompt_completion(row, tokenizer)
        total_tok = formatted["total_tokens"]

        if total_tok > max_length:
            fp = formatted["fingerprint"]
            if overlength_policy == "fail":
                raise OverlengthExampleError(
                    f"{split_name}[{idx}] exceeds max_length={max_length} "
                    f"(total_tokens={total_tok}, fingerprint={fp})."
                )
            excluded.append(
                {
                    "split": split_name,
                    "row_index": idx,
                    "fingerprint": fp,
                    "total_tokens": total_tok,
                    "max_length": max_length,
                    "reason": f"total_tokens ({total_tok}) > max_length ({max_length})",
                }
            )
            continue

        masked = build_masked_labels(formatted["_prompt_ids"], formatted["_completion_ids"])
        assert masked["labels"][: formatted["prompt_tokens"]] == [-100] * formatted["prompt_tokens"]
        assert masked["labels"][formatted["prompt_tokens"] :] == formatted["_completion_ids"]

        if len(decoded_checks) < 3:
            active_label_ids = [tid for tid in masked["labels"] if tid != -100]
            decoded_completion = tokenizer.decode(active_label_ids, skip_special_tokens=False)
            decoded_checks.append(
                {
                    "row_index": idx,
                    "fingerprint": formatted["fingerprint"],
                    "prompt_tokens": formatted["prompt_tokens"],
                    "completion_tokens": formatted["completion_tokens"],
                    "masked_prompt_tokens": sum(1 for x in masked["labels"] if x == -100),
                    "eos_in_completion_labels": tokenizer.eos_token_id in active_label_ids,
                    "decoded_completion_exact_match": decoded_completion == formatted["completion"],
                }
            )

        prompt_lens.append(formatted["prompt_tokens"])
        completion_lens.append(formatted["completion_tokens"])
        total_lens.append(total_tok)

        records.append(
            {
                "prompt": formatted["prompt"],
                "completion": formatted["completion"],
                "prompt_tokens": formatted["prompt_tokens"],
                "completion_tokens": formatted["completion_tokens"],
                "total_tokens": total_tok,
                "fingerprint": formatted["fingerprint"],
            }
        )

    stats = {
        "split": split_name,
        "source_path": str(path),
        "source_sha256": sha256_file(path),
        "input_rows": len(raw_lines),
        "kept_rows": len(records),
        "excluded_rows": len(excluded),
        "max_length": max_length,
        "overlength_policy": overlength_policy,
        "prompt_tokens": _summarize_lengths(prompt_lens),
        "completion_tokens": _summarize_lengths(completion_lens),
        "total_tokens": _summarize_lengths(total_lens),
        "decoded_mask_checks": decoded_checks,
    }
    return records, stats, excluded


def prepare_sft_datasets(
    train_path: str | Path,
    val_path: str | Path,
    tokenizer: Any,
    max_length: int = DEFAULT_MAX_LENGTH,
    overlength_policy: str = "fail",
    checksums_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run SFT preprocessing on train and val splits only."""
    t_path = guard_not_test_path(train_path)
    v_path = guard_not_test_path(val_path)
    c_path = Path(checksums_path) if checksums_path else None

    hashes = verify_v1_dataset_hashes(t_path, v_path, c_path)
    train_records, train_stats, train_excluded = preprocess_split(
        t_path, "train", tokenizer, max_length=max_length, overlength_policy=overlength_policy
    )
    val_records, val_stats, val_excluded = preprocess_split(
        v_path, "val", tokenizer, max_length=max_length, overlength_policy=overlength_policy
    )

    report = {
        "model_id": DEFAULT_MODEL_ID,
        "model_revision": DEFAULT_MODEL_REVISION,
        "eos_token": tokenizer.eos_token,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token": tokenizer.pad_token,
        "pad_token_id": tokenizer.pad_token_id,
        "max_length": max_length,
        "overlength_policy": overlength_policy,
        "input_hashes": hashes,
        "splits": {
            "train": train_stats,
            "val": val_stats,
        },
        "excluded_count": len(train_excluded) + len(val_excluded),
    }

    return {
        "train": train_records,
        "val": val_records,
        "report": report,
        "excluded": train_excluded + val_excluded,
    }


def save_sft_artifacts(
    prepared: dict[str, Any],
    preprocessed_dir: str | Path,
    report_path: str | Path,
    excluded_manifest_path: str | Path,
) -> dict[str, Path]:
    """Write preprocessed prompt-completion JSONL files and preprocessing report."""
    out_dir = Path(preprocessed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_path = Path(report_path)
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    exc_path = Path(excluded_manifest_path)
    exc_path.parent.mkdir(parents=True, exist_ok=True)

    train_out = out_dir / "train_sft.jsonl"
    val_out = out_dir / "val_sft.jsonl"

    for split_key, target in [("train", train_out), ("val", val_out)]:
        with target.open("w", encoding="utf-8") as f:
            for rec in prepared[split_key]:
                f.write(
                    json.dumps(
                        {"prompt": rec["prompt"], "completion": rec["completion"]},
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    report = dict(prepared["report"])
    report["output_hashes"] = {
        "train_sft": sha256_file(train_out),
        "val_sft": sha256_file(val_out),
    }
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if prepared["excluded"]:
        exc_path.write_text(json.dumps(prepared["excluded"], indent=2) + "\n", encoding="utf-8")

    return {
        "train_sft": train_out,
        "val_sft": val_out,
        "report": rep_path,
    }


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess V1 train/val splits for SFT.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--train", default=None)
    parser.add_argument("--val", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--overlength-policy", choices=["fail", "exclude"], default=None)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Validate without writing files.")
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    model_cfg = cfg["model"]
    data_cfg = cfg["data"]

    train_path = Path(args.train) if args.train else REPO_ROOT / data_cfg["train_file"]
    val_path = Path(args.val) if args.val else REPO_ROOT / data_cfg["val_file"]
    checksums_path = REPO_ROOT / data_cfg["v1_checksums_file"]
    max_length = args.max_length or int(data_cfg["max_length"])
    policy = args.overlength_policy or data_cfg["overlength_policy"]

    tokenizer = load_qwen_tokenizer(
        model_id=model_cfg["model_id"],
        revision=model_cfg["revision"],
        local_files_only=args.local_files_only,
    )
    prepared = prepare_sft_datasets(
        train_path=train_path,
        val_path=val_path,
        tokenizer=tokenizer,
        max_length=max_length,
        overlength_policy=policy,
        checksums_path=checksums_path,
    )

    if not args.dry_run:
        save_sft_artifacts(
            prepared=prepared,
            preprocessed_dir=Path(args.out_dir) if args.out_dir else REPO_ROOT / data_cfg["preprocessed_dir"],
            report_path=REPO_ROOT / data_cfg["preprocessing_report"],
            excluded_manifest_path=REPO_ROOT / data_cfg["excluded_manifest"],
        )

    print(json.dumps(prepared["report"], indent=2))


if __name__ == "__main__":
    main()
