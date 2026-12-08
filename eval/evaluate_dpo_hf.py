"""
evaluate_dpo_hf.py
==================
Controlled 3-way Hugging Face + PEFT evaluation on the frozen Experiment V1 test split:
  1. HF Base (`Qwen/Qwen2.5-3B-Instruct`, pinned revision, 4-bit NF4, FP16 compute)
  2. HF SFT V1 (`Base + experiments/sft_v1/adapter`, read-only PEFT)
  3. HF DPO V1 (`Base + experiments/dpo_v1/adapter`, read-only PEFT — root policy, not `ref/`)

Reuses the exact test rows, tokenizer/ChatML prompt builder, greedy decoding (`temp=0.0`),
raw JSON parsing, exact-match scoring, and refusal scoring from `eval/evaluate_hf.py`.
Never modifies `experiments/v1/`, `experiments/sft_v1/adapter`, `experiments/dpo_v1/adapter`,
`eval/results_base_v1.json`, `eval/results_sft_v1.json`, or `eval/comparison_v1.md`.

Outputs:
  - experiments/dpo_v1/results_dpo_v1.json
  - experiments/dpo_v1/model_comparison_v1.json
  - experiments/dpo_v1/model_comparison_v1.md
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.evaluate_hf import (  # noqa: E402
    DEFAULT_ADAPTER_DIR as DEFAULT_SFT_ADAPTER_DIR,
    DEFAULT_BASE_MODEL,
    DEFAULT_CHECKSUMS_PATH,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_OLLAMA_BASE_PATH,
    DEFAULT_REVISION,
    DEFAULT_SEED,
    DEFAULT_TEMPERATURE,
    DEFAULT_TEST_PATH,
    collect_runtime_info,
    evaluate_hf_model,
    load_and_verify_test_rows,
    load_hf_base_model,
    load_hf_tokenizer,
)
from scripts.prepare_dpo_data import parse_json_object, validate_tool_call_schema  # noqa: E402

DEFAULT_DPO_ADAPTER_DIR = REPO_ROOT / "experiments" / "dpo_v1" / "adapter"
DEFAULT_HISTORICAL_SFT_JSON = REPO_ROOT / "eval" / "results_sft_v1.json"
DEFAULT_OUT_DPO_JSON = REPO_ROOT / "experiments" / "dpo_v1" / "results_dpo_v1.json"
DEFAULT_OUT_CMP_JSON = REPO_ROOT / "experiments" / "dpo_v1" / "model_comparison_v1.json"
DEFAULT_OUT_CMP_MD = REPO_ROOT / "experiments" / "dpo_v1" / "model_comparison_v1.md"

PROTECTED_HISTORICAL_PATHS = {
    "results_base.json",
    "results_base_v1.json",
    "results_sft_v1.json",
    "comparison_v1.md",
}


def guard_dpo_eval_output_path(path: str | Path) -> Path:
    """Block writing into experiments/v1/, adapter dirs, or historical baseline files."""
    resolved = Path(path).resolve()
    for protected_dir in (
        (REPO_ROOT / "experiments" / "v1").resolve(),
        (REPO_ROOT / "experiments" / "sft_v1").resolve(),
        (REPO_ROOT / "experiments" / "dpo_v1" / "adapter").resolve(),
    ):
        if resolved == protected_dir or protected_dir in resolved.parents:
            raise ValueError(f"Refusing to write inside protected directory: {resolved}")
    if resolved.name.lower() in PROTECTED_HISTORICAL_PATHS:
        raise ValueError(f"Refusing to overwrite historical evaluation report: {resolved}")
    return Path(path)


def verify_dpo_adapter_distinct_from_sft(
    peft_model: Any,
    sft_adapter_name: str = "sft_v1",
    dpo_adapter_name: str = "dpo_v1",
) -> float:
    """Confirm loaded DPO weights differ meaningfully from SFT V1 weights."""
    params = dict(peft_model.named_parameters())
    sft_keys = [k for k in params if f".{sft_adapter_name}." in k and "lora_" in k]
    if not sft_keys:
        raise RuntimeError(f"No LoRA parameters found for SFT adapter `{sft_adapter_name}`.")

    max_diff = 0.0
    for sk in sft_keys:
        dk = sk.replace(f".{sft_adapter_name}.", f".{dpo_adapter_name}.")
        if dk not in params:
            raise RuntimeError(f"Missing corresponding DPO adapter parameter: {dk}")
        diff = float((params[dk].detach().cpu().float() - params[sk].detach().cpu().float()).abs().max().item())
        max_diff = max(max_diff, diff)

    if max_diff <= 1e-6:
        raise AssertionError(
            f"Loaded `{dpo_adapter_name}` weights match `{sft_adapter_name}` (max_diff={max_diff}); "
            "verify root DPO policy adapter rather than `ref/` is loaded."
        )
    return round(max_diff, 8)


def compute_tool_call_metrics(
    test_rows: list[dict[str, Any]],
    scored_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute auxiliary tool-call correctness and schema validity across tool-call categories."""
    tool_cats = {"synth_tool_call", "hf_hermes"}
    total = 0
    schema_valid = 0
    exact = 0
    valid_json = 0

    by_cat: dict[str, dict[str, int]] = {}
    for test_row, scored in zip(test_rows, scored_rows):
        cat = scored["category"]
        if cat not in tool_cats:
            continue
        total += 1
        bucket = by_cat.setdefault(cat, {"count": 0, "valid_json": 0, "schema_valid": 0, "exact_match": 0})
        bucket["count"] += 1
        if scored["valid_json"]:
            valid_json += 1
            bucket["valid_json"] += 1
        if scored["exact_match"]:
            exact += 1
            bucket["exact_match"] += 1
        ok_schema, _ = validate_tool_call_schema(test_row, scored["output"])
        if ok_schema and cat == "synth_tool_call":
            cand_obj, cand_ok = parse_json_object(scored["output"])
            ok_schema = bool(cand_ok and isinstance(cand_obj, dict) and "tool" in cand_obj)
        if ok_schema:
            schema_valid += 1
            bucket["schema_valid"] += 1

    pct = lambda num, den: round(num / den * 100.0, 2) if den else 0.0
    cat_summary = {
        cat: {
            "count": b["count"],
            "valid_json_rate_pct": pct(b["valid_json"], b["count"]),
            "schema_valid_rate_pct": pct(b["schema_valid"], b["count"]),
            "exact_match_rate_pct": pct(b["exact_match"], b["count"]),
        }
        for cat, b in sorted(by_cat.items())
    }
    return {
        "count": total,
        "valid_json_rate_pct": pct(valid_json, total),
        "schema_valid_count": schema_valid,
        "schema_valid_rate_pct": pct(schema_valid, total),
        "exact_match_count": exact,
        "exact_match_rate_pct": pct(exact, total),
        "by_tool_category": cat_summary,
    }


def _compute_metric_deltas(cand_m: dict[str, Any], ref_m: dict[str, Any]) -> dict[str, float]:
    keys = (
        "valid_json_rate_pct",
        "exact_match_rate_pct",
        "refusal_precision_pct",
        "refusal_recall_pct",
        "refusal_f1_pct",
        "avg_latency_ms",
        "avg_tokens_per_sec",
    )
    return {k: round(float(cand_m[k]) - float(ref_m[k]), 2) for k in keys if k in cand_m and k in ref_m}


def build_three_way_comparison(
    hf_base_res: dict[str, Any],
    hf_sft_res: dict[str, Any],
    hf_dpo_res: dict[str, Any],
    test_rows: list[dict[str, Any]],
    meta: dict[str, Any],
    historical_sft_path: Path | None = DEFAULT_HISTORICAL_SFT_JSON,
    ollama_base_path: Path | None = DEFAULT_OLLAMA_BASE_PATH,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build standalone results_dpo_v1.json and 3-way model_comparison_v1.json payloads."""
    tool_base = compute_tool_call_metrics(test_rows, hf_base_res["rows"])
    tool_sft = compute_tool_call_metrics(test_rows, hf_sft_res["rows"])
    tool_dpo = compute_tool_call_metrics(test_rows, hf_dpo_res["rows"])

    sft_rows_by_idx = {r["row"]: r for r in hf_sft_res["rows"]}
    dpo_rows_by_idx = {r["row"]: r for r in hf_dpo_res["rows"]}
    improved_exact: list[dict[str, Any]] = []
    regressed_exact: list[dict[str, Any]] = []
    for row_idx in sorted(sft_rows_by_idx.keys()):
        sr = sft_rows_by_idx[row_idx]
        dr = dpo_rows_by_idx[row_idx]
        if not sr["exact_match"] and dr["exact_match"]:
            improved_exact.append({"row": row_idx, "category": dr["category"], "user_prompt": dr["user_prompt"][:160]})
        elif sr["exact_match"] and not dr["exact_match"]:
            regressed_exact.append({"row": row_idx, "category": dr["category"], "user_prompt": dr["user_prompt"][:160]})

    category_deltas: dict[str, dict[str, Any]] = {}
    for cat in sorted(hf_dpo_res["category_breakdown"].keys()):
        bc = hf_base_res["category_breakdown"].get(cat, {})
        sc = hf_sft_res["category_breakdown"].get(cat, {})
        dc = hf_dpo_res["category_breakdown"][cat]
        category_deltas[cat] = {
            "count": dc["count"],
            "dpo_vs_sft_valid_json_delta_pct": round(dc["valid_json_rate_pct"] - sc.get("valid_json_rate_pct", 0.0), 2),
            "dpo_vs_sft_exact_match_delta_pct": round(dc["exact_match_rate_pct"] - sc.get("exact_match_rate_pct", 0.0), 2),
            "dpo_vs_base_exact_match_delta_pct": round(dc["exact_match_rate_pct"] - bc.get("exact_match_rate_pct", 0.0), 2),
        }

    historical_ref: dict[str, Any] = {}
    if historical_sft_path and historical_sft_path.exists():
        hist = json.loads(historical_sft_path.read_text(encoding="utf-8"))
        historical_ref["eval_results_sft_v1"] = {
            "source_file": str(historical_sft_path),
            "hf_base_metrics": hist.get("hf_base", {}).get("metrics", {}),
            "hf_sft_v1_metrics": hist.get("hf_sft_v1", {}).get("metrics", {}),
        }
    if ollama_base_path and ollama_base_path.exists():
        raw_ol = json.loads(ollama_base_path.read_text(encoding="utf-8"))
        historical_ref["ollama_base_v1"] = {
            "source_file": str(ollama_base_path),
            "metrics": raw_ol.get("metrics", {}),
        }

    results_dpo = {
        "meta": dict(meta, experiment="dpo_v1"),
        "metrics": hf_dpo_res["metrics"],
        "category_breakdown": hf_dpo_res["category_breakdown"],
        "tool_call_metrics": tool_dpo,
        "runtime_gpu_metrics": hf_dpo_res.get("runtime_gpu", {}),
        "rows": hf_dpo_res["rows"],
    }

    comparison = {
        "meta": meta,
        "models": {
            "hf_base": {
                "metrics": hf_base_res["metrics"],
                "category_breakdown": hf_base_res["category_breakdown"],
                "tool_call_metrics": tool_base,
                "runtime_gpu_metrics": hf_base_res.get("runtime_gpu", {}),
            },
            "hf_sft_v1": {
                "metrics": hf_sft_res["metrics"],
                "category_breakdown": hf_sft_res["category_breakdown"],
                "tool_call_metrics": tool_sft,
                "runtime_gpu_metrics": hf_sft_res.get("runtime_gpu", {}),
            },
            "hf_dpo_v1": {
                "metrics": hf_dpo_res["metrics"],
                "category_breakdown": hf_dpo_res["category_breakdown"],
                "tool_call_metrics": tool_dpo,
                "runtime_gpu_metrics": hf_dpo_res.get("runtime_gpu", {}),
            },
        },
        "deltas": {
            "dpo_vs_sft": _compute_metric_deltas(hf_dpo_res["metrics"], hf_sft_res["metrics"]),
            "dpo_vs_base": _compute_metric_deltas(hf_dpo_res["metrics"], hf_base_res["metrics"]),
            "sft_vs_base": _compute_metric_deltas(hf_sft_res["metrics"], hf_base_res["metrics"]),
            "dpo_vs_sft_tool_schema_valid_pct": round(
                tool_dpo["schema_valid_rate_pct"] - tool_sft["schema_valid_rate_pct"], 2
            ),
        },
        "category_deltas": category_deltas,
        "row_level_sft_vs_dpo_changes": {
            "improved_exact_match_count": len(improved_exact),
            "regressed_exact_match_count": len(regressed_exact),
            "improved_rows": improved_exact,
            "regressed_rows": regressed_exact,
        },
        "historical_reference_untouched": historical_ref,
    }
    return results_dpo, comparison


def render_three_way_comparison_markdown(comparison: dict[str, Any]) -> str:
    """Render experiments/dpo_v1/model_comparison_v1.md cleanly."""
    meta = comparison["meta"]
    bm = comparison["models"]["hf_base"]["metrics"]
    sm = comparison["models"]["hf_sft_v1"]["metrics"]
    dm = comparison["models"]["hf_dpo_v1"]["metrics"]
    ds = comparison["deltas"]["dpo_vs_sft"]
    db = comparison["deltas"]["dpo_vs_base"]

    def fmt_delta(val: float, suffix: str = "%") -> str:
        sign = "+" if val >= 0 else ""
        return f"{sign}{val:.2f}{suffix}"

    lines = [
        "# Controlled Three-Way Evaluation — HF Base vs. SFT V1 vs. DPO V1",
        "",
        f"- **Generated:** `{meta['timestamp']}`",
        f"- **Base Model:** `{meta['base_model']}` (revision `{meta['revision']}`)",
        f"- **SFT Adapter:** `{meta['sft_adapter_path']}`",
        f"- **DPO Adapter:** `{meta['dpo_adapter_path']}` (verified policy != SFT, max tensor diff `{meta.get('dpo_vs_sft_max_weight_diff')}`)",
        f"- **Frozen Test Set:** `{meta['data']}` (`{meta['n_total']}` examples, SHA-256 `{meta['test_sha256']}`)",
        f"- **Decoding & Quantization:** `{meta['quantization']}`, `{meta['compute_dtype']}`, `temperature={meta['temperature']}`, `do_sample=False`, `seed={meta['seed']}`, `max_new_tokens={meta['max_new_tokens']}`",
        "",
        "## 1. Overall Metrics (250 Frozen Test Examples)",
        "",
        "| Metric | HF Base | HF SFT V1 | HF DPO V1 | Delta (DPO - SFT) | Delta (DPO - Base) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        f"| **Valid JSON (%)** | {bm['valid_json_rate_pct']:.2f}% | {sm['valid_json_rate_pct']:.2f}% | **{dm['valid_json_rate_pct']:.2f}%** | {fmt_delta(ds['valid_json_rate_pct'])} | {fmt_delta(db['valid_json_rate_pct'])} |",
        f"| **Exact Match (%)** | {bm['exact_match_rate_pct']:.2f}% | {sm['exact_match_rate_pct']:.2f}% | **{dm['exact_match_rate_pct']:.2f}%** | {fmt_delta(ds['exact_match_rate_pct'])} | {fmt_delta(db['exact_match_rate_pct'])} |",
        f"| **Refusal Precision (%)** | {bm['refusal_precision_pct']:.2f}% | {sm['refusal_precision_pct']:.2f}% | **{dm['refusal_precision_pct']:.2f}%** | {fmt_delta(ds['refusal_precision_pct'])} | {fmt_delta(db['refusal_precision_pct'])} |",
        f"| **Refusal Recall (%)** | {bm['refusal_recall_pct']:.2f}% | {sm['refusal_recall_pct']:.2f}% | **{dm['refusal_recall_pct']:.2f}%** | {fmt_delta(ds['refusal_recall_pct'])} | {fmt_delta(db['refusal_recall_pct'])} |",
        f"| **Refusal F1 (%)** | {bm['refusal_f1_pct']:.2f}% | {sm['refusal_f1_pct']:.2f}% | **{dm['refusal_f1_pct']:.2f}%** | {fmt_delta(ds['refusal_f1_pct'])} | {fmt_delta(db['refusal_f1_pct'])} |",
        f"| **Avg Latency (ms)** | {bm['avg_latency_ms']:.1f} | {sm['avg_latency_ms']:.1f} | {dm['avg_latency_ms']:.1f} | {fmt_delta(ds['avg_latency_ms'], ' ms')} | {fmt_delta(db['avg_latency_ms'], ' ms')} |",
        f"| **Throughput (tok/s)** | {bm['avg_tokens_per_sec']:.2f} | {sm['avg_tokens_per_sec']:.2f} | {dm['avg_tokens_per_sec']:.2f} | {fmt_delta(ds['avg_tokens_per_sec'], ' t/s')} | {fmt_delta(db['avg_tokens_per_sec'], ' t/s')} |",
        "",
        "## 2. Auxiliary Tool-Call Schema Correctness (`synth_tool_call` + `hf_hermes`)",
        "",
        "| Model | Tool Examples | Valid JSON (%) | Schema-Valid Tool Call (%) | Exact Match (%) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for label, key in [("HF Base", "hf_base"), ("HF SFT V1", "hf_sft_v1"), ("HF DPO V1", "hf_dpo_v1")]:
        tm = comparison["models"][key]["tool_call_metrics"]
        lines.append(
            f"| {label} | {tm['count']} | {tm['valid_json_rate_pct']:.2f}% | {tm['schema_valid_rate_pct']:.2f}% | {tm['exact_match_rate_pct']:.2f}% |"
        )

    lines.extend([
        "",
        "## 3. Category-Wise Breakdown (Valid JSON / Exact Match)",
        "",
        "| Category | Rows | HF Base | HF SFT V1 | HF DPO V1 | DPO vs SFT Exact Delta |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    bcats = comparison["models"]["hf_base"]["category_breakdown"]
    scats = comparison["models"]["hf_sft_v1"]["category_breakdown"]
    dcats = comparison["models"]["hf_dpo_v1"]["category_breakdown"]
    cdeltas = comparison["category_deltas"]
    for cat in sorted(dcats.keys()):
        b = bcats.get(cat, {})
        s = scats.get(cat, {})
        d = dcats[cat]
        em_delta = cdeltas[cat]["dpo_vs_sft_exact_match_delta_pct"]
        lines.append(
            f"| `{cat}` | {d['count']} | "
            f"{b.get('valid_json_rate_pct', 0.0):.2f}% / {b.get('exact_match_rate_pct', 0.0):.2f}% | "
            f"{s.get('valid_json_rate_pct', 0.0):.2f}% / {s.get('exact_match_rate_pct', 0.0):.2f}% | "
            f"{d['valid_json_rate_pct']:.2f}% / {d['exact_match_rate_pct']:.2f}% | "
            f"{fmt_delta(em_delta)} |"
        )

    changes = comparison["row_level_sft_vs_dpo_changes"]
    lines.extend([
        "",
        "## 4. Row-Level Exact Match Changes (SFT V1 -> DPO V1)",
        "",
        f"- **Improved (SFT miss -> DPO exact match):** `{changes['improved_exact_match_count']}` rows",
        f"- **Regressed (SFT exact match -> DPO miss):** `{changes['regressed_exact_match_count']}` rows",
        "",
        "## 5. Runtime & GPU Peak Memory",
        "",
        "| Model | Eval Runtime (s) | Peak Allocated VRAM (GB) |",
        "| :--- | :---: | :---: |",
    ])
    for label, key in [("HF Base", "hf_base"), ("HF SFT V1", "hf_sft_v1"), ("HF DPO V1", "hf_dpo_v1")]:
        rg = comparison["models"][key].get("runtime_gpu_metrics", {})
        lines.append(f"| {label} | {rg.get('eval_runtime_s', 0.0):.2f} | {rg.get('peak_vram_gb', 0.0):.2f} |")

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run controlled 3-way HF evaluation (Base vs SFT V1 vs DPO V1).")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--sft-adapter", default=str(DEFAULT_SFT_ADAPTER_DIR))
    parser.add_argument("--dpo-adapter", default=str(DEFAULT_DPO_ADAPTER_DIR))
    parser.add_argument("--data", default=str(DEFAULT_TEST_PATH))
    parser.add_argument("--checksums", default=str(DEFAULT_CHECKSUMS_PATH))
    parser.add_argument("--out-dpo-json", default=str(DEFAULT_OUT_DPO_JSON))
    parser.add_argument("--out-cmp-json", default=str(DEFAULT_OUT_CMP_JSON))
    parser.add_argument("--out-cmp-md", default=str(DEFAULT_OUT_CMP_MD))
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting existing DPO eval outputs.")
    parser.add_argument("--no-4bit", action="store_true")
    args = parser.parse_args()

    out_dpo_json = guard_dpo_eval_output_path(args.out_dpo_json)
    out_cmp_json = guard_dpo_eval_output_path(args.out_cmp_json)
    out_cmp_md = guard_dpo_eval_output_path(args.out_cmp_md)

    existing = [p for p in (out_dpo_json, out_cmp_json, out_cmp_md) if Path(p).exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            "Refusing to overwrite existing DPO evaluation outputs without --overwrite: "
            + ", ".join(str(p) for p in existing)
        )

    import torch
    from peft import PeftModel

    run_started = time.perf_counter()
    test_rows, test_hash = load_and_verify_test_rows(args.data, args.checksums, expected_count=250)
    runtime_info = collect_runtime_info()
    tokenizer = load_hf_tokenizer(args.base_model, args.revision)
    base_model = load_hf_base_model(args.base_model, args.revision, load_in_4bit=not args.no_4bit)

    def _run_eval(model_obj: Any, label: str) -> dict[str, Any]:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        res = evaluate_hf_model(
            model=model_obj,
            tokenizer=tokenizer,
            test_rows=test_rows,
            label=label,
            max_new_tokens=args.max_new_tokens,
            seed=args.seed,
            temperature=DEFAULT_TEMPERATURE,
        )
        res["runtime_gpu"] = {
            "eval_runtime_s": round(time.perf_counter() - t0, 2),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0,
        }
        return res

    # 1. HF Base (unmodified base model before attaching adapters)
    hf_base_res = _run_eval(base_model, "hf_base")

    # 2. HF SFT V1
    sft_dir = Path(args.sft_adapter)
    if not sft_dir.exists():
        raise FileNotFoundError(f"SFT adapter directory not found: {sft_dir}")
    peft_model = PeftModel.from_pretrained(base_model, str(sft_dir), adapter_name="sft_v1", is_trainable=False)
    peft_model.set_adapter("sft_v1")
    peft_model.eval()
    peft_model.config.use_cache = True
    hf_sft_res = _run_eval(peft_model, "hf_sft_v1")

    # 3. HF DPO V1 (root policy adapter, not ref/ subfolder)
    dpo_dir = Path(args.dpo_adapter)
    if not dpo_dir.exists():
        raise FileNotFoundError(f"DPO adapter directory not found: {dpo_dir}")
    load_sig = inspect.signature(peft_model.load_adapter).parameters
    if "is_trainable" in load_sig:
        peft_model.load_adapter(str(dpo_dir), adapter_name="dpo_v1", is_trainable=False)
    else:
        peft_model.load_adapter(str(dpo_dir), adapter_name="dpo_v1")
    peft_model.set_adapter("dpo_v1")
    peft_model.eval()
    peft_model.config.use_cache = True
    dpo_vs_sft_max_diff = verify_dpo_adapter_distinct_from_sft(peft_model, "sft_v1", "dpo_v1")
    hf_dpo_res = _run_eval(peft_model, "hf_dpo_v1")

    meta = {
        "base_model": args.base_model,
        "revision": args.revision,
        "sft_adapter_path": str(sft_dir),
        "dpo_adapter_path": str(dpo_dir),
        "dpo_vs_sft_max_weight_diff": dpo_vs_sft_max_diff,
        "data": str(args.data),
        "test_sha256": test_hash,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total_wall_clock_s": round(time.perf_counter() - run_started, 2),
        "n_total": len(test_rows),
        "temperature": DEFAULT_TEMPERATURE,
        "seed": args.seed,
        "max_new_tokens": args.max_new_tokens,
        "quantization": "fp16" if args.no_4bit else "4bit_nf4",
        "compute_dtype": "float16",
        "runtime": runtime_info,
    }
    results_dpo, comparison = build_three_way_comparison(
        hf_base_res=hf_base_res,
        hf_sft_res=hf_sft_res,
        hf_dpo_res=hf_dpo_res,
        test_rows=test_rows,
        meta=meta,
    )
    md_text = render_three_way_comparison_markdown(comparison)

    Path(out_dpo_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_dpo_json).write_text(json.dumps(results_dpo, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    Path(out_cmp_json).write_text(json.dumps(comparison, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    Path(out_cmp_md).write_text(md_text, encoding="utf-8")
    print(f"[DONE] Saved DPO eval -> {out_dpo_json}, comparison JSON -> {out_cmp_json}, Markdown -> {out_cmp_md}")


if __name__ == "__main__":
    main()
