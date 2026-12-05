"""
evaluate_hf.py — Controlled Hugging Face + PEFT evaluation pipeline for Schema-Align SLM.

Evaluates BOTH:
  1. Controlled HF Base Model (`Qwen/Qwen2.5-3B-Instruct`, pinned revision)
  2. Controlled HF SFT V1 Model (same base + `experiments/sft_v1/adapter` via PEFT)

against the frozen V1 test split (`experiments/v1/dataset/test.jsonl`, 250 rows)
using the exact same scoring rules as `eval/evaluate.py`, and generates:
  - `eval/results_sft_v1.json`
  - `eval/comparison_v1.md`

Preserves all files under `experiments/v1/` and never overwrites `eval/results_base_v1.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as importlib_md
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
DEFAULT_REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
DEFAULT_ADAPTER_DIR = REPO_ROOT / "experiments" / "sft_v1" / "adapter"
DEFAULT_TEST_PATH = REPO_ROOT / "experiments" / "v1" / "dataset" / "test.jsonl"
DEFAULT_CHECKSUMS_PATH = REPO_ROOT / "experiments" / "v1" / "checksums.sha256"
DEFAULT_OLLAMA_BASE_PATH = REPO_ROOT / "eval" / "results_base_v1.json"
DEFAULT_OUT_JSON = REPO_ROOT / "eval" / "results_sft_v1.json"
DEFAULT_OUT_MD = REPO_ROOT / "eval" / "comparison_v1.md"

DEFAULT_SEED = 42
DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_NEW_TOKENS = 512

DISALLOWED_EVAL_INPUTS = {"train.jsonl", "val.jsonl", "train_sft.jsonl", "val_sft.jsonl"}
PROTECTED_OUTPUT_NAMES = {"results_base.json", "results_base_v1.json"}


# ─────────────────────────── isolation & integrity guards ────────

def guard_only_test_path(path: str | Path) -> Path:
    """Reject any non-test split path during evaluation."""
    p = Path(path)
    if p.name.lower() in DISALLOWED_EVAL_INPUTS:
        raise ValueError(f"Refusing to evaluate on non-test split: {p}")
    return p


def guard_safe_output_path(path: str | Path) -> Path:
    """Prevent overwriting frozen V1 artifacts or baseline reports."""
    p = Path(path).resolve()
    v1_dir = (REPO_ROOT / "experiments" / "v1").resolve()
    if p == v1_dir or v1_dir in p.parents:
        raise ValueError(f"Refusing to write inside frozen Experiment V1 directory: {p}")
    if p.name.lower() in PROTECTED_OUTPUT_NAMES:
        raise ValueError(f"Refusing to overwrite protected baseline report: {p}")
    return Path(path)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def row_fingerprint(row: dict[str, Any]) -> str:
    canonical = json.dumps(row, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_and_verify_test_rows(
    test_path: str | Path = DEFAULT_TEST_PATH,
    checksums_path: str | Path | None = DEFAULT_CHECKSUMS_PATH,
    expected_count: int = 250,
) -> tuple[list[dict[str, Any]], str]:
    """Load test.jsonl, verify V1 SHA-256 hash, count, and row uniqueness."""
    path = guard_only_test_path(test_path)
    if not path.exists():
        raise FileNotFoundError(f"Test dataset not found: {path}")

    actual_hash = sha256_file(path)
    if checksums_path is not None and Path(checksums_path).exists():
        expected_map: dict[str, str] = {}
        for line in Path(checksums_path).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or "  " not in line:
                continue
            digest, rel = line.split("  ", 1)
            expected_map[rel.replace("\\", "/")] = digest
        try:
            rel_key = path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
        except ValueError:
            rel_key = path.as_posix()
        if rel_key in expected_map and expected_map[rel_key] != actual_hash:
            raise ValueError(
                f"Checksum mismatch for {rel_key}: expected {expected_map[rel_key]}, got {actual_hash}"
            )

    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if expected_count is not None and len(rows) != expected_count:
        raise ValueError(f"Expected {expected_count} test examples, found {len(rows)}")

    fps = [row_fingerprint(r) for r in rows]
    if len(fps) != len(set(fps)):
        raise ValueError("Duplicate rows detected in test dataset.")

    return rows, actual_hash


# ─────────────────────────── scoring (exact parity w/ evaluate.py) ─

def try_parse(text: str) -> tuple[Any, bool]:
    """Return (parsed_obj_or_None, is_valid_json_bool) on raw text without fence stripping."""
    try:
        return json.loads(text), True
    except json.JSONDecodeError:
        return None, False


def is_refusal(obj: Any) -> bool:
    """Ground truth or model output counts as a refusal when error == 'missing_info'."""
    return isinstance(obj, dict) and obj.get("error") == "missing_info"


def exact_match(pred: Any, gt: Any) -> bool:
    """Deep equality comparison (order-insensitive for dicts, order-sensitive for lists)."""
    return pred == gt


def classify_test_row(row: dict[str, Any]) -> str:
    """Categorize a V1 test row for diagnostic breakdown."""
    msgs = row["messages"]
    sys_c = msgs[0]["content"]
    gt_obj, _ = try_parse(msgs[-1]["content"])
    if "You are a precise tool-calling assistant." not in sys_c:
        return "hf_hermes"
    if is_refusal(gt_obj):
        return "refusal"
    if isinstance(gt_obj, dict) and "tool" in gt_obj:
        return "synth_tool_call"
    return "synth_json_extract"


def score_row(
    row_idx: int,
    test_row: dict[str, Any],
    raw_output: str,
    latency_ms: float,
    tokens_per_sec: float,
    generated_tokens: int = 0,
    error_msg: str | None = None,
) -> dict[str, Any]:
    """Score a single model response using the exact rules from eval/evaluate.py."""
    messages = test_row["messages"]
    gt_text = messages[-1]["content"]
    gt_obj, _ = try_parse(gt_text)

    pred_obj, valid_json = try_parse(raw_output)
    em = bool(valid_json and gt_obj is not None and exact_match(pred_obj, gt_obj))

    gt_is_refusal = is_refusal(gt_obj)
    pred_is_refusal = is_refusal(pred_obj) if valid_json else False

    return {
        "row": row_idx,
        "category": classify_test_row(test_row),
        "user_prompt": messages[1]["content"] if len(messages) > 1 else "",
        "gt": gt_text,
        "output": raw_output,
        "valid_json": valid_json,
        "exact_match": em,
        "gt_refusal": gt_is_refusal,
        "pred_refusal": pred_is_refusal,
        "latency_ms": round(latency_ms, 1),
        "tokens_per_sec": round(tokens_per_sec, 2),
        "generated_tokens": int(generated_tokens),
        "error": error_msg,
    }


def aggregate_metrics(scored_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute aggregate metrics matching eval/evaluate.py."""
    n_total = len(scored_rows)
    if n_total == 0:
        raise ValueError("Cannot aggregate metrics over 0 rows.")

    n_valid_json = sum(1 for r in scored_rows if r["valid_json"])
    n_exact_match = sum(1 for r in scored_rows if r["exact_match"])

    n_gt_refusal = sum(1 for r in scored_rows if r["gt_refusal"])
    n_pred_refusal = sum(1 for r in scored_rows if r["pred_refusal"])
    n_true_pos = sum(1 for r in scored_rows if r["gt_refusal"] and r["pred_refusal"])
    n_false_pos = sum(1 for r in scored_rows if r["pred_refusal"] and not r["gt_refusal"])
    n_false_neg = sum(1 for r in scored_rows if r["gt_refusal"] and not r["pred_refusal"])

    valid_json_rate = n_valid_json / n_total * 100
    exact_match_rate = n_exact_match / n_total * 100

    refusal_precision = (n_true_pos / n_pred_refusal * 100) if n_pred_refusal else 0.0
    refusal_recall = (n_true_pos / n_gt_refusal * 100) if n_gt_refusal else 0.0
    refusal_f1 = (
        (2 * refusal_precision * refusal_recall / (refusal_precision + refusal_recall))
        if (refusal_precision + refusal_recall) > 0
        else 0.0
    )

    latencies = [r["latency_ms"] for r in scored_rows]
    tps_vals = [r["tokens_per_sec"] for r in scored_rows if r["tokens_per_sec"] > 0]
    avg_latency = sum(latencies) / len(latencies) if latencies else 0.0
    avg_tps = sum(tps_vals) / len(tps_vals) if tps_vals else 0.0

    return {
        "valid_json_rate_pct": round(valid_json_rate, 2),
        "exact_match_rate_pct": round(exact_match_rate, 2),
        "refusal_precision_pct": round(refusal_precision, 2),
        "refusal_recall_pct": round(refusal_recall, 2),
        "refusal_f1_pct": round(refusal_f1, 2),
        "n_gt_refusals": n_gt_refusal,
        "n_pred_refusals": n_pred_refusal,
        "n_true_positive_refusals": n_true_pos,
        "n_false_positive_refusals": n_false_pos,
        "n_false_negative_refusals": n_false_neg,
        "avg_latency_ms": round(avg_latency, 1),
        "avg_tokens_per_sec": round(avg_tps, 2),
    }


def compute_category_breakdown(scored_rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Compute Valid JSON and Exact Match rates per dataset category."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for r in scored_rows:
        grouped.setdefault(r.get("category", "unknown"), []).append(r)

    summary: dict[str, dict[str, Any]] = {}
    for cat, items in sorted(grouped.items()):
        n = len(items)
        vj = sum(1 for x in items if x["valid_json"])
        em = sum(1 for x in items if x["exact_match"])
        summary[cat] = {
            "count": n,
            "valid_json_rate_pct": round(vj / n * 100, 2),
            "exact_match_rate_pct": round(em / n * 100, 2),
        }
    return summary


# ─────────────────────────── HF + PEFT inference ─────────────────

def collect_runtime_info() -> dict[str, Any]:
    info: dict[str, Any] = {"python": sys.version.split()[0]}
    for pkg in ["torch", "transformers", "peft", "bitsandbytes", "accelerate", "tokenizers"]:
        try:
            info[pkg] = importlib_md.version(pkg)
        except importlib_md.PackageNotFoundError:
            info[pkg] = "NOT INSTALLED"
    try:
        import torch

        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["gpu_vram_gb"] = round(props.total_memory / (1024**3), 2)
    except Exception as exc:
        info["cuda_error"] = str(exc)
    return info


def load_hf_tokenizer(
    model_id: str = DEFAULT_BASE_MODEL,
    revision: str = DEFAULT_REVISION,
) -> Any:
    """Load exact pinned Qwen2.5-3B-Instruct tokenizer preserving distinct PAD/EOS tokens."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, use_fast=True)
    if tokenizer.eos_token != "<|im_end|>" or tokenizer.pad_token != "<|endoftext|>":
        raise ValueError(
            f"Unexpected tokenizer tokens: eos={tokenizer.eos_token!r}, pad={tokenizer.pad_token!r}"
        )
    if tokenizer.pad_token_id == tokenizer.eos_token_id:
        raise ValueError("pad_token_id must remain distinct from eos_token_id.")
    return tokenizer


def resolve_device_map(cuda_available: bool) -> dict[str, int] | str:
    """Pin all layers to GPU 0 on CUDA to prevent silent CPU offload under device_map='auto'."""
    return {"": 0} if cuda_available else "auto"


def load_hf_base_model(
    model_id: str = DEFAULT_BASE_MODEL,
    revision: str = DEFAULT_REVISION,
    load_in_4bit: bool = True,
) -> Any:
    """Load pinned Qwen2.5-3B-Instruct base model in eval mode (4-bit NF4 by default)."""
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    device_map = resolve_device_map(torch.cuda.is_available())
    print(f"[MODEL] Using device_map={device_map!r}, load_in_4bit={load_in_4bit}, attn='sdpa'", flush=True)
    kwargs: dict[str, Any] = {
        "revision": revision,
        "torch_dtype": torch.float16,
        "attn_implementation": "sdpa",
        "device_map": device_map,
    }
    if load_in_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )

    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.eval()
    model.config.use_cache = True
    print(f"[MODEL] hf_device_map={getattr(model, 'hf_device_map', None)}", flush=True)
    return model


def attach_peft_adapter(base_model: Any, adapter_dir: str | Path = DEFAULT_ADAPTER_DIR) -> Any:
    """Load frozen PEFT LoRA adapter for read-only inference (is_trainable=False)."""
    from peft import PeftModel

    adapter_path = Path(adapter_dir)
    if not adapter_path.exists():
        raise FileNotFoundError(f"Adapter directory not found: {adapter_path}")

    peft_model = PeftModel.from_pretrained(
        base_model,
        str(adapter_path),
        is_trainable=False,
    )
    peft_model.eval()
    peft_model.config.use_cache = True
    return peft_model


def evaluate_hf_model(
    model: Any,
    tokenizer: Any,
    test_rows: list[dict[str, Any]],
    label: str,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    seed: int = DEFAULT_SEED,
    temperature: float = DEFAULT_TEMPERATURE,
) -> dict[str, Any]:
    """Run deterministic inference across all 250 test prompts and compute metrics."""
    import torch

    if temperature != 0.0:
        raise ValueError(f"Controlled evaluation requires temperature=0.0, got {temperature}")

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = next(model.parameters()).device
    scored_rows: list[dict[str, Any]] = []
    n_total = len(test_rows)
    eval_started = time.perf_counter()

    print(
        f"\n[EVAL: {label}] Running {n_total} prompts "
        f"(greedy, temp=0.0, seed={seed})...",
        flush=True,
    )

    for idx, row in enumerate(test_rows, 1):
        prompt_messages = row["messages"][:-1]
        prompt_text = tokenizer.apply_chat_template(
            prompt_messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(
            prompt_text,
            return_tensors="pt",
            add_special_tokens=False,
        )
        prompt_len = int(inputs["input_ids"].shape[1])
        inputs = {k: v.to(device) for k, v in inputs.items()}

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            with torch.inference_mode():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id,
                )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t1 = time.perf_counter()

            gen_ids = output_ids[0][prompt_len:]
            gen_count = int(gen_ids.shape[0])
            raw_out = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            elapsed_s = max(t1 - t0, 1e-9)
            latency_ms = elapsed_s * 1000.0
            tps = gen_count / elapsed_s
            error_msg = None
        except Exception as exc:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            raw_out = ""
            gen_count = 0
            latency_ms = (t1 - t0) * 1000.0
            tps = 0.0
            error_msg = str(exc)
            print(f"\n  [{label} row {idx:3d}] ERROR: {exc}", flush=True)

        scored = score_row(
            row_idx=idx,
            test_row=row,
            raw_output=raw_out,
            latency_ms=latency_ms,
            tokens_per_sec=tps,
            generated_tokens=gen_count,
            error_msg=error_msg,
        )
        scored_rows.append(scored)

        if idx == 1 or idx % 10 == 0 or idx == n_total:
            elapsed = time.perf_counter() - eval_started
            avg_per_prompt = elapsed / idx
            remaining = max(0.0, avg_per_prompt * (n_total - idx))
            vj_pct = sum(1 for r in scored_rows if r["valid_json"]) / idx * 100
            em_pct = sum(1 for r in scored_rows if r["exact_match"]) / idx * 100

            def format_duration(seconds: float) -> str:
                seconds = int(round(seconds))
                minutes, secs = divmod(seconds, 60)
                hours, minutes = divmod(minutes, 60)
                return f"{hours:d}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"

            print(
                f"  [{label}] {idx:3d}/{n_total} ({idx / n_total * 100:5.1f}%)"
                f" | VJ: {vj_pct:5.1f}% | EM: {em_pct:5.1f}%"
                f" | last: {latency_ms:6.0f}ms"
                f" | elapsed: {format_duration(elapsed)}"
                f" | ETA: {format_duration(remaining)}",
                flush=True,
            )

    metrics = aggregate_metrics(scored_rows)
    categories = compute_category_breakdown(scored_rows)
    return {
        "metrics": metrics,
        "category_breakdown": categories,
        "rows": scored_rows,
    }


# ─────────────────────────── report generation ───────────────────

def render_comparison_markdown(report: dict[str, Any]) -> str:
    """Render eval/comparison_v1.md distinguishing HF controlled comparison vs Ollama baseline."""
    meta = report["meta"]
    hf_base_m = report["hf_base"]["metrics"]
    hf_sft_m = report["hf_sft_v1"]["metrics"]
    ollama_ref = report.get("ollama_base_v1_reference", {})
    ollama_m = ollama_ref.get("metrics") if isinstance(ollama_ref, dict) else None

    def delta_str(sft_val: float, base_val: float, suffix: str = "%") -> str:
        d = sft_val - base_val
        sign = "+" if d >= 0 else ""
        return f"{sign}{d:.2f}{suffix}"

    lines = [
        "# Experiment V1 — Controlled Evaluation & SFT Comparison Report",
        "",
        f"- **Generated:** `{meta['timestamp']}`",
        f"- **Base Model:** `{meta['base_model']}` (revision `{meta['revision']}`)",
        f"- **SFT Adapter:** `{meta['adapter_path']}` (PEFT LoRA, read-only inference)",
        f"- **Test Dataset:** `{meta['data']}` (`{meta['n_total']}` frozen examples, SHA-256 `{meta['test_sha256'][:16]}...`)",
        f"- **Controlled Runtime & Settings:** Hugging Face `transformers` + `peft`, `{meta['quantization']}`, `{meta['compute_dtype']}`, `temperature={meta['temperature']}`, `seed={meta['seed']}`, `max_new_tokens={meta['max_new_tokens']}`",
        "",
        "> **Runtime & Quantization Note:** The original baseline in `eval/results_base_v1.json` ran via **Ollama (`qwen2.5:3b`, `Q4_K_M` GGUF, `llama.cpp` runtime and Go chat template)**. The controlled comparison below runs **both** the untrained base model and the trained SFT V1 adapter inside the **identical Hugging Face + PEFT (`4-bit NF4`, `torch.float16`, exact pinned tokenizer/chat template)** runtime so SFT gains are measured without runtime or quantization confounders.",
        "",
        "## 1. Controlled Hugging Face Comparison (Base vs SFT V1)",
        "",
        "| Metric | HF Base (`Qwen2.5-3B-Instruct` NF4) | HF SFT V1 (`Base + PEFT Adapter`) | Controlled Delta (SFT - Base) |",
        "| :--- | :---: | :---: | :---: |",
        f"| **Valid JSON Rate** | {hf_base_m['valid_json_rate_pct']:.2f}% | **{hf_sft_m['valid_json_rate_pct']:.2f}%** | {delta_str(hf_sft_m['valid_json_rate_pct'], hf_base_m['valid_json_rate_pct'])} |",
        f"| **Exact Key + Value Match** | {hf_base_m['exact_match_rate_pct']:.2f}% | **{hf_sft_m['exact_match_rate_pct']:.2f}%** | {delta_str(hf_sft_m['exact_match_rate_pct'], hf_base_m['exact_match_rate_pct'])} |",
        f"| **Refusal Precision** | {hf_base_m['refusal_precision_pct']:.2f}% | **{hf_sft_m['refusal_precision_pct']:.2f}%** | {delta_str(hf_sft_m['refusal_precision_pct'], hf_base_m['refusal_precision_pct'])} |",
        f"| **Refusal Recall** | {hf_base_m['refusal_recall_pct']:.2f}% | **{hf_sft_m['refusal_recall_pct']:.2f}%** | {delta_str(hf_sft_m['refusal_recall_pct'], hf_base_m['refusal_recall_pct'])} |",
        f"| **Refusal F1** | {hf_base_m['refusal_f1_pct']:.2f}% | **{hf_sft_m['refusal_f1_pct']:.2f}%** | {delta_str(hf_sft_m['refusal_f1_pct'], hf_base_m['refusal_f1_pct'])} |",
        f"| **GT / Pred / TP Refusals** | {hf_base_m['n_gt_refusals']} / {hf_base_m['n_pred_refusals']} / {hf_base_m['n_true_positive_refusals']} | {hf_sft_m['n_gt_refusals']} / {hf_sft_m['n_pred_refusals']} / {hf_sft_m['n_true_positive_refusals']} | — |",
        f"| **Avg Latency / Prompt** | {hf_base_m['avg_latency_ms']:.1f} ms | {hf_sft_m['avg_latency_ms']:.1f} ms | {delta_str(hf_sft_m['avg_latency_ms'], hf_base_m['avg_latency_ms'], ' ms')} |",
        f"| **Throughput** | {hf_base_m['avg_tokens_per_sec']:.2f} t/s | {hf_sft_m['avg_tokens_per_sec']:.2f} t/s | {delta_str(hf_sft_m['avg_tokens_per_sec'], hf_base_m['avg_tokens_per_sec'], ' t/s')} |",
        "",
        "## 2. Category Breakdown (Controlled HF Base vs HF SFT V1)",
        "",
        "| Category | Test Rows | HF Base Valid JSON / Exact Match | HF SFT V1 Valid JSON / Exact Match |",
        "| :--- | :---: | :---: | :---: |",
    ]

    base_cats = report["hf_base"]["category_breakdown"]
    sft_cats = report["hf_sft_v1"]["category_breakdown"]
    for cat in sorted(sft_cats.keys()):
        bc = base_cats.get(cat, {})
        sc = sft_cats[cat]
        lines.append(
            f"| `{cat}` | {sc['count']} | "
            f"{bc.get('valid_json_rate_pct', 0.0):.2f}% / {bc.get('exact_match_rate_pct', 0.0):.2f}% | "
            f"**{sc['valid_json_rate_pct']:.2f}% / {sc['exact_match_rate_pct']:.2f}%** |"
        )

    lines.extend([
        "",
        "## 3. Original Deployment Baseline Reference (Ollama `Q4_K_M` — Non-Comparable Runtime)",
        "",
    ])

    if ollama_m:
        lines.extend([
            "Recorded separately in `eval/results_base_v1.json` (`qwen2.5:3b`, Ollama `Q4_K_M` GGUF, `llama.cpp` runtime):",
            "",
            "| Metric | Ollama Base V1 (`qwen2.5:3b` `Q4_K_M`) |",
            "| :--- | :---: |",
            f"| **Valid JSON Rate** | {ollama_m['valid_json_rate_pct']:.2f}% |",
            f"| **Exact Key + Value Match** | {ollama_m['exact_match_rate_pct']:.2f}% |",
            f"| **Refusal Precision / Recall / F1** | {ollama_m['refusal_precision_pct']:.2f}% / {ollama_m['refusal_recall_pct']:.2f}% / {ollama_m['refusal_f1_pct']:.2f}% |",
            f"| **Avg Latency / Throughput** | {ollama_m['avg_latency_ms']:.1f} ms / {ollama_m['avg_tokens_per_sec']:.2f} t/s |",
        ])
    else:
        lines.append("_Ollama baseline reference file (`eval/results_base_v1.json`) was not available._")

    lines.append("")
    return "\n".join(lines)


def save_reports(
    report: dict[str, Any],
    out_json: str | Path = DEFAULT_OUT_JSON,
    out_md: str | Path = DEFAULT_OUT_MD,
) -> tuple[Path, Path]:
    json_path = guard_safe_output_path(out_json)
    md_path = guard_safe_output_path(out_md)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)

    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(render_comparison_markdown(report), encoding="utf-8")
    return json_path, md_path


# ─────────────────────────── CLI entry point ─────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate HF base + PEFT SFT V1 on frozen test.jsonl.")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--adapter", default=str(DEFAULT_ADAPTER_DIR))
    parser.add_argument("--data", default=str(DEFAULT_TEST_PATH))
    parser.add_argument("--checksums", default=str(DEFAULT_CHECKSUMS_PATH))
    parser.add_argument("--ollama-baseline", default=str(DEFAULT_OLLAMA_BASE_PATH))
    parser.add_argument("--out-json", default=str(DEFAULT_OUT_JSON))
    parser.add_argument("--out-md", default=str(DEFAULT_OUT_MD))
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--no-4bit", action="store_true", help="Load FP16 instead of 4-bit NF4.")
    args = parser.parse_args()

    guard_safe_output_path(args.out_json)
    guard_safe_output_path(args.out_md)

    run_started = time.perf_counter()

    print(f"[BOOT] Evaluation process started (PID={os.getpid()})", flush=True)
    print(f"[BOOT] Python version: {sys.version.split()[0]}", flush=True)
    print(f"[BOOT] Working directory: {Path.cwd()}", flush=True)
    print(f"[BOOT] Script path: {Path(__file__).resolve()}", flush=True)

    print("\n[1/6] [DATA] Verifying frozen V1 test dataset...", flush=True)
    t_step = time.perf_counter()
    test_rows, test_hash = load_and_verify_test_rows(
        test_path=args.data,
        checksums_path=args.checksums,
        expected_count=250,
    )
    print(
        f"[DATA] Test data verified: {len(test_rows)} rows | SHA-256: {test_hash[:16]}... "
        f"({time.perf_counter() - t_step:.2f}s)",
        flush=True,
    )

    print("[2/6] [RUNTIME] Collecting runtime information...", flush=True)
    t_step = time.perf_counter()
    runtime_info = collect_runtime_info()
    print(f"[RUNTIME] {runtime_info} ({time.perf_counter() - t_step:.2f}s)", flush=True)

    print("[3/6] [TOKENIZER] Starting download/load...", flush=True)
    t_step = time.perf_counter()
    tokenizer = load_hf_tokenizer(args.base_model, args.revision)
    print(f"[TOKENIZER] Loaded successfully ({time.perf_counter() - t_step:.2f}s)", flush=True)

    print("[4/6] [MODEL] Starting base model load (4-bit NF4 unless --no-4bit)...", flush=True)
    t_step = time.perf_counter()
    base_model = load_hf_base_model(
        model_id=args.base_model,
        revision=args.revision,
        load_in_4bit=not args.no_4bit,
    )
    print(f"[MODEL] Base model loaded successfully ({time.perf_counter() - t_step:.2f}s)", flush=True)

    # 1. Evaluate unmodified pinned HF base model
    print("[BASE] Starting Base evaluation...", flush=True)
    hf_base_res = evaluate_hf_model(
        model=base_model,
        tokenizer=tokenizer,
        test_rows=test_rows,
        label="hf_base",
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
        temperature=DEFAULT_TEMPERATURE,
    )

    # 2. Attach frozen PEFT LoRA adapter (is_trainable=False) and evaluate SFT V1
    print("\n[5/6] [ADAPTER] Starting adapter load...", flush=True)
    t_step = time.perf_counter()
    sft_model = attach_peft_adapter(base_model, adapter_dir=args.adapter)
    print(f"[ADAPTER] SFT adapter loaded successfully ({time.perf_counter() - t_step:.2f}s)", flush=True)
    print("[SFT] Starting SFT evaluation...", flush=True)
    hf_sft_res = evaluate_hf_model(
        model=sft_model,
        tokenizer=tokenizer,
        test_rows=test_rows,
        label="hf_sft_v1",
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
        temperature=DEFAULT_TEMPERATURE,
    )

    ollama_ref: dict[str, Any] = {}
    ollama_path = Path(args.ollama_baseline)
    if ollama_path.exists():
        raw_ollama = json.loads(ollama_path.read_text(encoding="utf-8"))
        ollama_ref = {
            "source_file": str(ollama_path),
            "meta": raw_ollama.get("meta", {}),
            "metrics": raw_ollama.get("metrics", {}),
            "runtime_note": "Ollama Q4_K_M GGUF (llama.cpp); separate deployment baseline, not directly apples-to-apples with HF 4-bit NF4.",
        }

    report = {
        "meta": {
            "experiment": "sft_v1",
            "base_model": args.base_model,
            "revision": args.revision,
            "adapter_path": str(args.adapter),
            "data": str(args.data),
            "test_sha256": test_hash,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "n_total": len(test_rows),
            "temperature": DEFAULT_TEMPERATURE,
            "seed": args.seed,
            "max_new_tokens": args.max_new_tokens,
            "quantization": "fp16" if args.no_4bit else "4bit_nf4",
            "compute_dtype": "float16",
            "runtime": runtime_info,
        },
        "metrics": hf_sft_res["metrics"],
        "hf_base": hf_base_res,
        "hf_sft_v1": hf_sft_res,
        "ollama_base_v1_reference": ollama_ref,
    }

    print("\n[6/6] [REPORT] Saving evaluation reports...", flush=True)
    json_path, md_path = save_reports(report, args.out_json, args.out_md)
    total_elapsed = time.perf_counter() - run_started
    print(f"[REPORT] Saved JSON report -> {json_path}", flush=True)
    print(f"[REPORT] Saved Markdown comparison -> {md_path}", flush=True)
    print(f"[DONE] Evaluation completed in {total_elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
