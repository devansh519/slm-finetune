"""
evaluate_gguf_ollama.py
=======================
Controlled local evaluation of the merged & quantized SFT Q4_K_M GGUF model
(`schema-align-sft:latest`) served via Ollama against the frozen V1 test split
(`experiments/v1/dataset/test.jsonl`, 250 examples).

Reuses frozen test verification, category classification, and exact scoring
helpers from `eval/evaluate_hf.py` and `eval/evaluate_dpo_hf.py`.
Never modifies `experiments/v1/`, baseline reports, or HF evaluation files.

Outputs (protected by --overwrite):
  - eval/results_sft_gguf_v1.json
  - eval/comparison_gguf_v1.md
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.evaluate_dpo_hf import compute_tool_call_metrics  # noqa: E402
from eval.evaluate_hf import (  # noqa: E402
    DEFAULT_CHECKSUMS_PATH,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_OLLAMA_BASE_PATH,
    DEFAULT_SEED,
    DEFAULT_TEMPERATURE,
    DEFAULT_TEST_PATH,
    aggregate_metrics,
    classify_test_row,
    compute_category_breakdown,
    guard_safe_output_path,
    load_and_verify_test_rows,
    score_row,
)

DEFAULT_OLLAMA_MODEL = "schema-align-sft:latest"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_TIMEOUT_S = 120
DEFAULT_HF_SFT_PATH = REPO_ROOT / "eval" / "results_sft_v1.json"
DEFAULT_OUT_JSON = REPO_ROOT / "eval" / "results_sft_gguf_v1.json"
DEFAULT_OUT_MD = REPO_ROOT / "eval" / "comparison_gguf_v1.md"

PROTECTED_GGUF_OUTPUT_NAMES = {
    "results_base.json",
    "results_base_v1.json",
    "results_sft_v1.json",
    "comparison_v1.md",
    "results_dpo_v1.json",
    "model_comparison_v1.json",
    "model_comparison_v1.md",
}

WARMUP_MESSAGES = [
    {"role": "system", "content": "Respond ONLY with a valid raw JSON object."},
    {"role": "user", "content": "Return status ready."},
]


def guard_gguf_output_path(path: str | Path) -> Path:
    """Block writing inside frozen/training experiment dirs or overwriting historical reports."""
    guard_safe_output_path(path)
    resolved = Path(path).resolve()
    for protected_dir in (
        (REPO_ROOT / "experiments" / "sft_v1").resolve(),
        (REPO_ROOT / "experiments" / "dpo_v1").resolve(),
    ):
        if resolved == protected_dir or protected_dir in resolved.parents:
            raise ValueError(f"Refusing to write inside protected experiment directory: {resolved}")
    if resolved.name.lower() in PROTECTED_GGUF_OUTPUT_NAMES:
        raise ValueError(f"Refusing to overwrite protected evaluation file: {resolved}")
    return Path(path)


def check_outputs_not_existing(paths: list[Path], overwrite: bool) -> None:
    """Refuse to overwrite existing GGUF evaluation artifacts unless --overwrite is passed."""
    existing = [p for p in paths if Path(p).exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Refusing to overwrite existing output files without --overwrite: "
            + ", ".join(str(p) for p in existing)
        )


def _http_get_json(url: str, timeout: float = 10.0) -> dict[str, Any]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_post_json(url: str, payload: dict[str, Any], timeout: float = DEFAULT_TIMEOUT_S) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def verify_ollama_model_installed(
    base_url: str = DEFAULT_OLLAMA_URL,
    model_name: str = DEFAULT_OLLAMA_MODEL,
    timeout: float = 10.0,
    get_json_fn: Callable[[str, float], dict[str, Any]] | None = None,
) -> list[str]:
    """Query /api/tags and ensure the requested Ollama model tag is installed."""
    get_fn = get_json_fn or _http_get_json
    tags_url = f"{base_url.rstrip('/')}/api/tags"
    try:
        tags_resp = get_fn(tags_url, timeout)
    except Exception as exc:
        raise ConnectionError(
            f"Cannot reach Ollama server at {base_url} (/api/tags): {exc}. "
            "Ensure Ollama is running locally (`ollama serve`)."
        ) from exc

    if not isinstance(tags_resp, dict) or not isinstance(tags_resp.get("models"), list):
        raise ValueError(f"Malformed /api/tags response from {tags_url}: {tags_resp!r}")

    available = [
        str(m["name"])
        for m in tags_resp["models"]
        if isinstance(m, dict) and m.get("name")
    ]
    if model_name not in available:
        raise LookupError(
            f"Required Ollama model {model_name!r} is not installed. "
            f"Available models: {available}"
        )
    return available


def build_ollama_chat_payload(
    messages: list[dict[str, str]],
    model: str = DEFAULT_OLLAMA_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
    seed: int = DEFAULT_SEED,
    num_predict: int = DEFAULT_MAX_NEW_TOKENS,
) -> dict[str, Any]:
    """Build /api/chat payload without altering prompts or passing an Ollama tools array."""
    return {
        "model": model,
        "messages": [dict(m) for m in messages],
        "stream": False,
        "options": {
            "temperature": float(temperature),
            "seed": int(seed),
            "num_predict": int(num_predict),
        },
    }


def _extract_ollama_response_fields(resp: Any) -> tuple[str, int, int, int, int]:
    """Validate and extract message content and Ollama token/duration counters."""
    if not isinstance(resp, dict):
        raise ValueError(f"Malformed Ollama response (expected dict, got {type(resp).__name__})")
    if resp.get("error"):
        raise RuntimeError(f"Ollama API error: {resp['error']}")

    message = resp.get("message")
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        raise ValueError(f"Malformed Ollama response missing message.content: {resp!r}")

    raw_output = message["content"].strip()
    eval_count = int(resp.get("eval_count") or 0)
    eval_duration_ns = int(resp.get("eval_duration") or 0)
    prompt_eval_count = int(resp.get("prompt_eval_count") or 0)
    prompt_eval_duration_ns = int(resp.get("prompt_eval_duration") or 0)
    return raw_output, eval_count, eval_duration_ns, prompt_eval_count, prompt_eval_duration_ns


def compute_decode_tokens_per_sec(eval_count: int, eval_duration_ns: int) -> float:
    """Calculate decode-only tokens/second from Ollama eval_count and eval_duration (ns)."""
    if eval_count <= 0 or eval_duration_ns <= 0:
        return 0.0
    return eval_count / float(eval_duration_ns) * 1e9


def run_warmup(
    base_url: str = DEFAULT_OLLAMA_URL,
    model: str = DEFAULT_OLLAMA_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
    seed: int = DEFAULT_SEED,
    num_predict: int = DEFAULT_MAX_NEW_TOKENS,
    timeout: float = DEFAULT_TIMEOUT_S,
    post_json_fn: Callable[[str, dict[str, Any], float], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Execute one unscored warm-up inference to load the model into VRAM before benchmarking."""
    post_fn = post_json_fn or _http_post_json
    chat_url = f"{base_url.rstrip('/')}/api/chat"
    payload = build_ollama_chat_payload(
        messages=WARMUP_MESSAGES,
        model=model,
        temperature=temperature,
        seed=seed,
        num_predict=num_predict,
    )
    t0 = time.perf_counter()
    try:
        resp = post_fn(chat_url, payload, timeout)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        raw_out, eval_cnt, eval_ns, prompt_cnt, prompt_ns = _extract_ollama_response_fields(resp)
        return {
            "executed": True,
            "scored": False,
            "succeeded": True,
            "model": model,
            "latency_ms": latency_ms,
            "eval_count": eval_cnt,
            "eval_duration_ns": eval_ns,
            "prompt_eval_count": prompt_cnt,
            "prompt_eval_duration_ns": prompt_ns,
            "decode_tokens_per_sec": round(compute_decode_tokens_per_sec(eval_cnt, eval_ns), 2),
            "output_preview": raw_out[:120],
            "error": None,
        }
    except Exception as exc:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "executed": True,
            "scored": False,
            "succeeded": False,
            "model": model,
            "latency_ms": latency_ms,
            "eval_count": 0,
            "eval_duration_ns": 0,
            "prompt_eval_count": 0,
            "prompt_eval_duration_ns": 0,
            "decode_tokens_per_sec": 0.0,
            "output_preview": "",
            "error": str(exc),
        }


def evaluate_ollama_model(
    test_rows: list[dict[str, Any]],
    base_url: str = DEFAULT_OLLAMA_URL,
    model: str = DEFAULT_OLLAMA_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
    seed: int = DEFAULT_SEED,
    num_predict: int = DEFAULT_MAX_NEW_TOKENS,
    timeout: float = DEFAULT_TIMEOUT_S,
    post_json_fn: Callable[[str, dict[str, Any], float], dict[str, Any]] | None = None,
    progress_every: int = 10,
) -> dict[str, Any]:
    """Run deterministic Ollama /api/chat inference across all frozen test prompts."""
    if temperature != 0.0:
        raise ValueError(f"Controlled evaluation requires temperature=0.0, got {temperature}")

    post_fn = post_json_fn or _http_post_json
    chat_url = f"{base_url.rstrip('/')}/api/chat"
    scored_rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    total_prompt_tokens = 0
    total_generated_tokens = 0
    total_prompt_eval_ns = 0
    total_eval_ns = 0
    latencies_ms: list[float] = []

    n_total = len(test_rows)
    eval_started = time.perf_counter()

    for idx, row in enumerate(test_rows, 1):
        prompt_messages = row["messages"][:-1]
        payload = build_ollama_chat_payload(
            messages=prompt_messages,
            model=model,
            temperature=temperature,
            seed=seed,
            num_predict=num_predict,
        )

        t0 = time.perf_counter()
        eval_cnt = 0
        eval_ns = 0
        prompt_cnt = 0
        prompt_ns = 0
        decode_tps = 0.0
        raw_out = ""
        error_msg: str | None = None

        try:
            resp = post_fn(chat_url, payload, timeout)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            raw_out, eval_cnt, eval_ns, prompt_cnt, prompt_ns = _extract_ollama_response_fields(resp)
            decode_tps = compute_decode_tokens_per_sec(eval_cnt, eval_ns)
            total_prompt_tokens += prompt_cnt
            total_generated_tokens += eval_cnt
            total_prompt_eval_ns += prompt_ns
            total_eval_ns += eval_ns
        except Exception as exc:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            error_msg = str(exc)

        latencies_ms.append(round(latency_ms, 1))
        scored = score_row(
            row_idx=idx,
            test_row=row,
            raw_output=raw_out,
            latency_ms=latency_ms,
            tokens_per_sec=decode_tps,
            generated_tokens=eval_cnt,
            error_msg=error_msg,
        )
        scored["eval_count"] = eval_cnt
        scored["eval_duration_ns"] = eval_ns
        scored["prompt_eval_count"] = prompt_cnt
        scored["prompt_eval_duration_ns"] = prompt_ns
        scored["decode_tokens_per_sec"] = round(decode_tps, 2)
        scored_rows.append(scored)

        if error_msg is not None:
            errors.append(
                {
                    "row": idx,
                    "category": scored["category"],
                    "error": error_msg,
                }
            )

        if progress_every and (idx == 1 or idx % progress_every == 0 or idx == n_total):
            vj_pct = sum(1 for r in scored_rows if r["valid_json"]) / idx * 100.0
            em_pct = sum(1 for r in scored_rows if r["exact_match"]) / idx * 100.0
            print(
                f"  [ollama:{model}] {idx:3d}/{n_total} ({idx / n_total * 100:5.1f}%)"
                f" | VJ: {vj_pct:5.1f}% | EM: {em_pct:5.1f}%"
                f" | last: {latency_ms:6.0f}ms | decode: {decode_tps:5.1f} t/s",
                flush=True,
            )

    total_wall_clock_s = round(time.perf_counter() - eval_started, 2)
    base_metrics = aggregate_metrics(scored_rows)
    median_latency_ms = round(float(statistics.median(latencies_ms)), 1) if latencies_ms else 0.0
    overall_decode_tps = round(compute_decode_tokens_per_sec(total_generated_tokens, total_eval_ns), 2)

    metrics = dict(base_metrics)
    metrics.update(
        {
            "median_latency_ms": median_latency_ms,
            "avg_decode_tokens_per_sec": base_metrics["avg_tokens_per_sec"],
            "overall_decode_tokens_per_sec": overall_decode_tps,
            "throughput_metric": "decode_only_eval_count_over_eval_duration",
            "total_prompt_tokens": total_prompt_tokens,
            "total_generated_tokens": total_generated_tokens,
            "total_prompt_eval_duration_s": round(total_prompt_eval_ns / 1e9, 2),
            "total_eval_duration_s": round(total_eval_ns / 1e9, 2),
            "total_eval_wall_clock_s": total_wall_clock_s,
            "error_count": len(errors),
        }
    )

    return {
        "metrics": metrics,
        "category_breakdown": compute_category_breakdown(scored_rows),
        "tool_call_metrics": compute_tool_call_metrics(test_rows, scored_rows),
        "errors": errors,
        "rows": scored_rows,
    }


def _enrich_baseline_categories(
    baseline_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Compute category breakdown for legacy baseline rows using frozen test categories."""
    if not baseline_rows or len(baseline_rows) != len(test_rows):
        return {}
    enriched: list[dict[str, Any]] = []
    for row, test_row in zip(baseline_rows, test_rows):
        copy = dict(row)
        copy["category"] = copy.get("category") or classify_test_row(test_row)
        enriched.append(copy)
    return compute_category_breakdown(enriched)


def _metric_delta(cand: dict[str, Any], ref: dict[str, Any], keys: tuple[str, ...]) -> dict[str, float]:
    return {
        k: round(float(cand[k]) - float(ref[k]), 2)
        for k in keys
        if k in cand and k in ref
    }


def build_gguf_results_and_comparison(
    eval_result: dict[str, Any],
    test_rows: list[dict[str, Any]],
    meta: dict[str, Any],
    warmup: dict[str, Any],
    ollama_base_path: Path | None = DEFAULT_OLLAMA_BASE_PATH,
    hf_sft_path: Path | None = DEFAULT_HF_SFT_PATH,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Assemble results_sft_gguf_v1.json payload and side-by-side comparison structure."""
    gguf_metrics = eval_result["metrics"]
    gguf_cats = eval_result["category_breakdown"]
    gguf_tool = eval_result["tool_call_metrics"]

    ollama_base_ref: dict[str, Any] = {}
    if ollama_base_path and ollama_base_path.exists():
        raw_base = json.loads(ollama_base_path.read_text(encoding="utf-8"))
        base_rows = raw_base.get("rows", [])
        base_cats = _enrich_baseline_categories(base_rows, test_rows)
        base_tool = compute_tool_call_metrics(
            test_rows,
            [dict(r, category=classify_test_row(t)) for r, t in zip(base_rows, test_rows)],
        ) if len(base_rows) == len(test_rows) else {}
        ollama_base_ref = {
            "source_file": str(ollama_base_path),
            "meta": raw_base.get("meta", {}),
            "metrics": raw_base.get("metrics", {}),
            "category_breakdown": base_cats,
            "tool_call_metrics": base_tool,
        }

    hf_sft_ref: dict[str, Any] = {}
    if hf_sft_path and hf_sft_path.exists():
        raw_hf = json.loads(hf_sft_path.read_text(encoding="utf-8"))
        hf_sft_block = raw_hf.get("hf_sft_v1", {})
        hf_sft_rows = hf_sft_block.get("rows", [])
        hf_tool = compute_tool_call_metrics(test_rows, hf_sft_rows) if len(hf_sft_rows) == len(test_rows) else {}
        hf_sft_ref = {
            "source_file": str(hf_sft_path),
            "meta": raw_hf.get("meta", {}),
            "metrics": hf_sft_block.get("metrics", {}),
            "category_breakdown": hf_sft_block.get("category_breakdown", {}),
            "tool_call_metrics": hf_tool,
        }

    delta_keys = (
        "valid_json_rate_pct",
        "exact_match_rate_pct",
        "refusal_precision_pct",
        "refusal_recall_pct",
        "refusal_f1_pct",
        "avg_latency_ms",
        "avg_tokens_per_sec",
    )
    deltas = {
        "gguf_sft_vs_ollama_base": (
            _metric_delta(gguf_metrics, ollama_base_ref["metrics"], delta_keys)
            if ollama_base_ref.get("metrics")
            else {}
        ),
        "gguf_sft_vs_hf_sft_accuracy_only": (
            _metric_delta(
                gguf_metrics,
                hf_sft_ref["metrics"],
                ("valid_json_rate_pct", "exact_match_rate_pct", "refusal_precision_pct", "refusal_recall_pct", "refusal_f1_pct"),
            )
            if hf_sft_ref.get("metrics")
            else {}
        ),
    }

    results_payload = {
        "meta": meta,
        "warmup": warmup,
        "metrics": gguf_metrics,
        "category_breakdown": gguf_cats,
        "tool_call_metrics": gguf_tool,
        "errors": eval_result["errors"],
        "comparison": {
            "ollama_base_v1": ollama_base_ref,
            "hf_sft_v1_reference": hf_sft_ref,
            "deltas": deltas,
        },
        "rows": eval_result["rows"],
    }
    return results_payload, results_payload["comparison"]


def render_gguf_comparison_markdown(results_payload: dict[str, Any]) -> str:
    """Render eval/comparison_gguf_v1.md with clear Ollama-vs-Ollama and HF-reference sections."""
    meta = results_payload["meta"]
    warmup = results_payload["warmup"]
    gm = results_payload["metrics"]
    gcats = results_payload["category_breakdown"]
    gtool = results_payload["tool_call_metrics"]
    cmp_data = results_payload["comparison"]
    base_ref = cmp_data.get("ollama_base_v1", {})
    bm = base_ref.get("metrics", {})
    bcats = base_ref.get("category_breakdown", {})
    hf_ref = cmp_data.get("hf_sft_v1_reference", {})
    hm = hf_ref.get("metrics", {})
    hcats = hf_ref.get("category_breakdown", {})
    delta_base = cmp_data.get("deltas", {}).get("gguf_sft_vs_ollama_base", {})
    delta_hf = cmp_data.get("deltas", {}).get("gguf_sft_vs_hf_sft_accuracy_only", {})

    def fmt_delta(val: float | None, suffix: str = "%") -> str:
        if val is None:
            return "—"
        sign = "+" if val >= 0 else ""
        return f"{sign}{val:.2f}{suffix}"

    lines = [
        "# Local GGUF Evaluation Report — Ollama `schema-align-sft:latest` (`Q4_K_M`)",
        "",
        f"- **Generated:** `{meta['timestamp']}`",
        f"- **Ollama Model:** `{meta['model']}` (`{meta['ollama_url']}`, `Q4_K_M` GGUF)",
        f"- **Frozen Test Set:** `{meta['data']}` (`{meta['n_total']}` examples, SHA-256 `{meta['test_sha256']}`)",
        f"- **Generation Options:** `temperature={meta['temperature']}`, `seed={meta['seed']}`, `num_predict={meta['num_predict']}` (`tools` array not passed; prompt `messages[:-1]` passed unchanged)",
        f"- **Warm-up Run (Unscored):** `succeeded={warmup['succeeded']}`, `latency_ms={warmup['latency_ms']}`, `decode_tps={warmup['decode_tokens_per_sec']}`",
        "",
        "## 1. Same-Runtime Comparison: Ollama Base (`Q4_K_M`) vs. Ollama SFT (`Q4_K_M`)",
        "",
        "| Metric | Ollama Base V1 (`qwen2.5:3b`) | Ollama SFT (`schema-align-sft:latest`) | Delta (SFT - Base) |",
        "| :--- | :---: | :---: | :---: |",
    ]
    if bm:
        lines.extend([
            f"| **Valid JSON (%)** | {bm['valid_json_rate_pct']:.2f}% | **{gm['valid_json_rate_pct']:.2f}%** | {fmt_delta(delta_base.get('valid_json_rate_pct'))} |",
            f"| **Exact Match (%)** | {bm['exact_match_rate_pct']:.2f}% | **{gm['exact_match_rate_pct']:.2f}%** | {fmt_delta(delta_base.get('exact_match_rate_pct'))} |",
            f"| **Refusal Precision (%)** | {bm['refusal_precision_pct']:.2f}% | **{gm['refusal_precision_pct']:.2f}%** | {fmt_delta(delta_base.get('refusal_precision_pct'))} |",
            f"| **Refusal Recall (%)** | {bm['refusal_recall_pct']:.2f}% | **{gm['refusal_recall_pct']:.2f}%** | {fmt_delta(delta_base.get('refusal_recall_pct'))} |",
            f"| **Refusal F1 (%)** | {bm['refusal_f1_pct']:.2f}% | **{gm['refusal_f1_pct']:.2f}%** | {fmt_delta(delta_base.get('refusal_f1_pct'))} |",
            f"| **Avg Latency (HTTP wall ms)** | {bm['avg_latency_ms']:.1f} ms | {gm['avg_latency_ms']:.1f} ms | {fmt_delta(delta_base.get('avg_latency_ms'), ' ms')} |",
            f"| **Median Latency (HTTP wall ms)** | — | {gm['median_latency_ms']:.1f} ms | — |",
            f"| **Decode-Only Throughput (t/s)** | {bm['avg_tokens_per_sec']:.2f} t/s | {gm['avg_decode_tokens_per_sec']:.2f} t/s | {fmt_delta(delta_base.get('avg_tokens_per_sec'), ' t/s')} |",
        ])
    else:
        lines.append("| _Ollama Base V1 reference (`eval/results_base_v1.json`) not available._ | — | — | — |")

    lines.extend([
        "",
        "## 2. Separate Cross-Runtime Accuracy Reference: HF SFT V1 (`4-bit NF4`, Colab T4)",
        "",
        "> **Cross-Runtime Caveat:** `HF SFT V1` ([eval/results_sft_v1.json](results_sft_v1.json)) ran unmerged LoRA adapters in Hugging Face + PEFT (`4-bit NF4`, `float16`, Colab T4) with Jinja `apply_chat_template`, whereas `Ollama SFT` ran merged `Q4_K_M` GGUF in `llama.cpp` locally. Accuracy figures serve as a quantization-preservation reference; latency and throughput are **not** directly comparable across runtimes.",
        "",
        "| Metric | HF SFT V1 (Reference Accuracy) | Ollama SFT (`Q4_K_M`) | Delta (GGUF - HF Ref) |",
        "| :--- | :---: | :---: | :---: |",
    ])
    if hm:
        lines.extend([
            f"| **Valid JSON (%)** | {hm['valid_json_rate_pct']:.2f}% | {gm['valid_json_rate_pct']:.2f}% | {fmt_delta(delta_hf.get('valid_json_rate_pct'))} |",
            f"| **Exact Match (%)** | {hm['exact_match_rate_pct']:.2f}% | {gm['exact_match_rate_pct']:.2f}% | {fmt_delta(delta_hf.get('exact_match_rate_pct'))} |",
            f"| **Refusal Precision (%)** | {hm['refusal_precision_pct']:.2f}% | {gm['refusal_precision_pct']:.2f}% | {fmt_delta(delta_hf.get('refusal_precision_pct'))} |",
            f"| **Refusal Recall (%)** | {hm['refusal_recall_pct']:.2f}% | {gm['refusal_recall_pct']:.2f}% | {fmt_delta(delta_hf.get('refusal_recall_pct'))} |",
            f"| **Refusal F1 (%)** | {hm['refusal_f1_pct']:.2f}% | {gm['refusal_f1_pct']:.2f}% | {fmt_delta(delta_hf.get('refusal_f1_pct'))} |",
        ])
    else:
        lines.append("| _HF SFT V1 reference (`eval/results_sft_v1.json`) not available._ | — | — | — |")

    lines.extend([
        "",
        "## 3. Category-Wise Breakdown (`Valid JSON / Exact Match`)",
        "",
        "| Category | Rows | Ollama Base (`Q4_K_M`) | Ollama SFT (`Q4_K_M`) | HF SFT V1 (Ref) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    for cat in sorted(gcats.keys()):
        g = gcats[cat]
        b = bcats.get(cat)
        h = hcats.get(cat)
        b_str = f"{b['valid_json_rate_pct']:.2f}% / {b['exact_match_rate_pct']:.2f}%" if b else "—"
        h_str = f"{h['valid_json_rate_pct']:.2f}% / {h['exact_match_rate_pct']:.2f}%" if h else "—"
        lines.append(
            f"| `{cat}` | {g['count']} | {b_str} | **{g['valid_json_rate_pct']:.2f}% / {g['exact_match_rate_pct']:.2f}%** | {h_str} |"
        )

    lines.extend([
        "",
        f"- **Tool-Call Schema Validity (`synth_tool_call` + `hf_hermes`):** `{gtool['schema_valid_count']}/{gtool['count']}` (`{gtool['schema_valid_rate_pct']:.2f}%`), Exact Match `{gtool['exact_match_count']}/{gtool['count']}` (`{gtool['exact_match_rate_pct']:.2f}%`).",
        "",
        "## 4. Latency, Throughput & Timing Methodology",
        "",
        "| Measure | Value | Definition |",
        "| :--- | :---: | :--- |",
        f"| **Avg HTTP Wall Latency** | `{gm['avg_latency_ms']:.1f} ms` | End-to-end `/api/chat` client wall time (excludes unscored warm-up) |",
        f"| **Median HTTP Wall Latency** | `{gm['median_latency_ms']:.1f} ms` | Median `/api/chat` wall latency across `{meta['n_total']}` examples |",
        f"| **Avg Decode-Only Throughput** | `{gm['avg_decode_tokens_per_sec']:.2f} t/s` | Mean per-row `eval_count / eval_duration * 1e9` (decode-only, excludes prefill) |",
        f"| **Aggregate Decode-Only Throughput** | `{gm['overall_decode_tokens_per_sec']:.2f} t/s` | Total `eval_count` / total `eval_duration` across scored rows |",
        f"| **Prompt / Generated Token Totals** | `{gm['total_prompt_tokens']}` / `{gm['total_generated_tokens']}` | Sum of Ollama `prompt_eval_count` and `eval_count` |",
        f"| **Total Eval Duration (Decode / Wall)** | `{gm['total_eval_duration_s']:.2f} s` / `{gm['total_eval_wall_clock_s']:.2f} s` | Summed Ollama `eval_duration` vs. total Python loop wall clock |",
        "",
        "## 5. Failures, Errors & Limitations",
        "",
        f"- **Inference / HTTP Errors:** `{gm['error_count']}` row(s).",
        f"- **Invalid Raw JSON Rows:** `{meta['n_total'] - sum(1 for r in results_payload['rows'] if r['valid_json'])}` / `{meta['n_total']}`.",
        f"- **Non-Exact-Match Rows:** `{meta['n_total'] - sum(1 for r in results_payload['rows'] if r['exact_match'])}` / `{meta['n_total']}`.",
        "- **Limitations:** Raw `json.loads()` exact-match penalizes semantically acceptable free-text paraphrases in `hf_hermes` and `refusal`. In addition, [Modelfile](../Modelfile) relies on GGUF-embedded Jinja chat formatting and EOS stopping (`<|im_end|>`) without explicit `PARAMETER stop` lines, and `num_predict=512` caps generation length consistently with `HF SFT V1` (`max_new_tokens=512`).",
        "",
    ])
    if results_payload["errors"]:
        lines.append("### Error Details")
        for err in results_payload["errors"]:
            lines.append(f"- Row `{err['row']}` (`{err['category']}`): `{err['error']}`")
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate local Ollama SFT Q4_K_M GGUF model on frozen V1 test.jsonl.")
    parser.add_argument("--model", default=DEFAULT_OLLAMA_MODEL)
    parser.add_argument("--url", default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--data", default=str(DEFAULT_TEST_PATH))
    parser.add_argument("--checksums", default=str(DEFAULT_CHECKSUMS_PATH))
    parser.add_argument("--ollama-baseline", default=str(DEFAULT_OLLAMA_BASE_PATH))
    parser.add_argument("--hf-sft-reference", default=str(DEFAULT_HF_SFT_PATH))
    parser.add_argument("--out-json", default=str(DEFAULT_OUT_JSON))
    parser.add_argument("--out-md", default=str(DEFAULT_OUT_MD))
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--num-predict", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S)
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting existing GGUF evaluation files.")
    args = parser.parse_args()

    out_json = guard_gguf_output_path(args.out_json)
    out_md = guard_gguf_output_path(args.out_md)
    check_outputs_not_existing([out_json, out_md], overwrite=args.overwrite)

    test_rows, test_hash = load_and_verify_test_rows(
        test_path=args.data,
        checksums_path=args.checksums,
        expected_count=250,
    )
    available_models = verify_ollama_model_installed(base_url=args.url, model_name=args.model)
    print(f"[OK] Verified Ollama model {args.model!r} at {args.url} (installed: {available_models})", flush=True)

    print("[WARMUP] Running 1 unscored warm-up inference...", flush=True)
    warmup = run_warmup(
        base_url=args.url,
        model=args.model,
        temperature=args.temperature,
        seed=args.seed,
        num_predict=args.num_predict,
        timeout=args.timeout,
    )
    print(f"[WARMUP] succeeded={warmup['succeeded']} latency={warmup['latency_ms']}ms", flush=True)

    print(f"[EVAL] Evaluating {args.model} across {len(test_rows)} frozen test prompts...", flush=True)
    eval_result = evaluate_ollama_model(
        test_rows=test_rows,
        base_url=args.url,
        model=args.model,
        temperature=args.temperature,
        seed=args.seed,
        num_predict=args.num_predict,
        timeout=args.timeout,
    )

    meta = {
        "experiment": "sft_gguf_v1",
        "model": args.model,
        "ollama_url": args.url,
        "quantization": "Q4_K_M",
        "runtime": "ollama_llama_cpp",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "data": str(args.data),
        "test_sha256": test_hash,
        "n_total": len(test_rows),
        "temperature": float(args.temperature),
        "seed": int(args.seed),
        "num_predict": int(args.num_predict),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    results_payload, _ = build_gguf_results_and_comparison(
        eval_result=eval_result,
        test_rows=test_rows,
        meta=meta,
        warmup=warmup,
        ollama_base_path=Path(args.ollama_baseline) if args.ollama_baseline else None,
        hf_sft_path=Path(args.hf_sft_reference) if args.hf_sft_reference else None,
    )
    md_text = render_gguf_comparison_markdown(results_payload)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    out_md.write_text(md_text, encoding="utf-8")

    m = results_payload["metrics"]
    print(
        f"[DONE] VJ={m['valid_json_rate_pct']:.2f}% | EM={m['exact_match_rate_pct']:.2f}% | "
        f"Refusal F1={m['refusal_f1_pct']:.2f}% | Avg Lat={m['avg_latency_ms']:.1f}ms | "
        f"Decode TPS={m['avg_decode_tokens_per_sec']:.2f} t/s"
    )
    print(f"[DONE] Saved JSON -> {out_json} and Markdown -> {out_md}")


if __name__ == "__main__":
    main()
