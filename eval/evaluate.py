"""
evaluate.py — Baseline evaluation of a local Ollama model against test.jsonl.

Metrics:
  1. Valid JSON Rate        – raw output parses with json.loads() (no fence stripping)
  2. Exact Match Rate       – parsed JSON == ground-truth JSON
  3. Refusal Precision/Recall – how well the model identifies missing-info cases
  4. Inference Speed        – avg latency (ms) and tokens/sec

Usage:
  python eval/evaluate.py [--model qwen2.5:3b] [--data data/processed/test.jsonl]
                          [--out eval/results_base.json] [--url http://localhost:11434]
"""

import json
import time
import argparse
import sys
import os
import urllib.request
import urllib.error
from datetime import datetime, timezone

# ─────────────────────────── CLI args ───────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--model",  default="qwen2.5:3b")
parser.add_argument("--data",   default="data/processed/test.jsonl")
parser.add_argument("--out",    default="eval/results_base.json")
parser.add_argument("--url",    default="http://localhost:11434")
parser.add_argument("--temperature", type=float, default=0.0)
args = parser.parse_args()

# ─────────────────────────── helpers ────────────────────────────

def strip_fences(text: str) -> str:
    """Remove markdown code fences if present — used ONLY for diagnostics, not for the Valid JSON metric."""
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        # drop opening fence line and closing ```
        inner = []
        for line in lines[1:]:
            if line.strip() == "```":
                break
            inner.append(line)
        return "\n".join(inner).strip()
    return text


def try_parse(text: str):
    """Return (parsed_obj_or_None, is_valid_json_bool).
    is_valid_json is True ONLY when the raw text (no fence stripping) is valid JSON.
    """
    try:
        return json.loads(text), True
    except json.JSONDecodeError:
        return None, False


def is_refusal(obj) -> bool:
    """Ground truth or model output counts as a refusal when error == 'missing_info'."""
    if not isinstance(obj, dict):
        return False
    return obj.get("error") == "missing_info"


def exact_match(pred, gt) -> bool:
    """Deep equality comparison (order-insensitive for dicts, order-sensitive for lists)."""
    return pred == gt


def ollama_chat(messages: list, model: str, base_url: str, temperature: float) -> dict:
    """
    POST to /api/chat and return the full response dict.
    Returns a dict with keys: content, eval_duration, eval_count, prompt_eval_count, total_duration
    """
    payload = json.dumps({
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": temperature, "seed": 42},
    }).encode()

    req = urllib.request.Request(
        f"{base_url}/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode())


# ─────────────────────────── load data ───────────────────────────
print(f"\n{'='*60}")
print(f"  Baseline Evaluation — {args.model}")
print(f"{'='*60}")
print(f"  Data  : {args.data}")
print(f"  Output: {args.out}")
print(f"  Temp  : {args.temperature}\n")

test_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), args.data) \
            if not os.path.isabs(args.data) else args.data

if not os.path.exists(test_path):
    # try relative to cwd
    test_path = args.data

rows = []
with open(test_path, encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            rows.append(json.loads(line))

print(f"  Loaded {len(rows)} rows from {test_path}\n")

# ─────────────────────────── verify Ollama is up ─────────────────
try:
    req = urllib.request.Request(f"{args.url}/api/tags")
    with urllib.request.urlopen(req, timeout=5) as r:
        tags_resp = json.loads(r.read())
    model_names = [m["name"] for m in tags_resp.get("models", [])]
    if not any(args.model in n for n in model_names):
        print(f"  [WARN] Model '{args.model}' not found in Ollama. Available: {model_names}")
        print("  Attempting anyway — Ollama may auto-pull if configured.\n")
    else:
        print(f"  [OK] Ollama running. Model '{args.model}' found.\n")
except Exception as e:
    print(f"  [ERROR] Cannot reach Ollama at {args.url}: {e}")
    print("  Make sure Ollama is running: `ollama serve`")
    sys.exit(1)

# ─────────────────────────── evaluation loop ─────────────────────
results = []
n_total           = len(rows)
n_valid_json      = 0
n_exact_match     = 0

# Refusal confusion matrix
n_gt_refusal      = 0  # ground truth IS a refusal
n_pred_refusal    = 0  # model predicted a refusal
n_true_pos        = 0  # both GT and pred are refusal
n_false_pos       = 0  # pred refusal but GT is not
n_false_neg       = 0  # GT refusal but pred is not

latencies_ms      = []
tokens_per_sec    = []

for i, row in enumerate(rows, 1):
    messages  = row["messages"]
    # Ground truth is the last assistant message
    gt_text   = messages[-1]["content"]
    gt_obj, _ = try_parse(gt_text)

    # Build the prompt: all messages except the last assistant turn
    prompt_messages = messages[:-1]

    # ── call Ollama ──────────────────────────────────────────────
    t0 = time.perf_counter()
    try:
        resp      = ollama_chat(prompt_messages, args.model, args.url, args.temperature)
        t1        = time.perf_counter()
        raw_out   = resp["message"]["content"].strip()
        latency   = (t1 - t0) * 1000  # ms

        # Tokens/sec from Ollama eval_duration (nanoseconds)
        eval_ns   = resp.get("eval_duration", 0)
        eval_toks = resp.get("eval_count", 0)
        tps       = (eval_toks / eval_ns * 1e9) if eval_ns > 0 else 0.0

        error_msg = None
    except Exception as e:
        t1        = time.perf_counter()
        raw_out   = ""
        latency   = (t1 - t0) * 1000
        tps       = 0.0
        error_msg = str(e)
        print(f"  [row {i:3d}] ERROR: {e}")

    latencies_ms.append(latency)
    if tps > 0:
        tokens_per_sec.append(tps)

    # ── metrics ─────────────────────────────────────────────────
    pred_obj, valid_json = try_parse(raw_out)

    if valid_json:
        n_valid_json += 1

    em = False
    if valid_json and gt_obj is not None:
        em = exact_match(pred_obj, gt_obj)
        if em:
            n_exact_match += 1

    # refusal tracking
    gt_is_refusal   = is_refusal(gt_obj)
    pred_is_refusal = is_refusal(pred_obj) if valid_json else False

    if gt_is_refusal:
        n_gt_refusal += 1
    if pred_is_refusal:
        n_pred_refusal += 1
    if gt_is_refusal and pred_is_refusal:
        n_true_pos += 1
    if pred_is_refusal and not gt_is_refusal:
        n_false_pos += 1
    if gt_is_refusal and not pred_is_refusal:
        n_false_neg += 1

    # progress
    bar_len   = 40
    filled    = int(bar_len * i / n_total)
    bar       = "█" * filled + "░" * (bar_len - filled)
    pct       = i / n_total * 100
    sys.stdout.write(
        f"\r  [{bar}] {i:3d}/{n_total}  "
        f"VJ:{n_valid_json/i*100:5.1f}%  "
        f"EM:{n_exact_match/i*100:5.1f}%  "
        f"{latency:6.0f}ms"
    )
    sys.stdout.flush()

    # store per-row result (compact)
    results.append({
        "row"           : i,
        "user_prompt"   : messages[1]["content"] if len(messages) > 1 else "",
        "gt"            : gt_text,
        "output"        : raw_out,
        "valid_json"    : valid_json,
        "exact_match"   : em,
        "gt_refusal"    : gt_is_refusal,
        "pred_refusal"  : pred_is_refusal,
        "latency_ms"    : round(latency, 1),
        "tokens_per_sec": round(tps, 2),
        "error"         : error_msg,
    })

print()  # newline after progress bar

# ─────────────────────────── aggregate metrics ───────────────────
valid_json_rate = n_valid_json  / n_total * 100
exact_match_rate= n_exact_match / n_total * 100

refusal_precision = (n_true_pos / n_pred_refusal * 100) if n_pred_refusal else 0.0
refusal_recall    = (n_true_pos / n_gt_refusal   * 100) if n_gt_refusal   else 0.0
refusal_f1        = (2 * refusal_precision * refusal_recall /
                     (refusal_precision + refusal_recall)
                    ) if (refusal_precision + refusal_recall) > 0 else 0.0

avg_latency  = sum(latencies_ms) / len(latencies_ms) if latencies_ms else 0.0
avg_tps      = sum(tokens_per_sec) / len(tokens_per_sec) if tokens_per_sec else 0.0

# ─────────────────────────── save JSON report ────────────────────
report = {
    "meta": {
        "model"       : args.model,
        "data"        : args.data,
        "timestamp"   : datetime.now(timezone.utc).isoformat(),
        "n_total"     : n_total,
        "temperature" : args.temperature,
    },
    "metrics": {
        "valid_json_rate_pct"      : round(valid_json_rate, 2),
        "exact_match_rate_pct"     : round(exact_match_rate, 2),
        "refusal_precision_pct"    : round(refusal_precision, 2),
        "refusal_recall_pct"       : round(refusal_recall, 2),
        "refusal_f1_pct"           : round(refusal_f1, 2),
        "n_gt_refusals"            : n_gt_refusal,
        "n_pred_refusals"          : n_pred_refusal,
        "n_true_positive_refusals" : n_true_pos,
        "n_false_positive_refusals": n_false_pos,
        "n_false_negative_refusals": n_false_neg,
        "avg_latency_ms"           : round(avg_latency, 1),
        "avg_tokens_per_sec"       : round(avg_tps, 2),
    },
    "rows": results,
}

out_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), args.out) \
           if not os.path.isabs(args.out) else args.out
if not os.path.exists(os.path.dirname(out_path)):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
if not os.path.exists(out_path.replace("results_base.json", "")):
    out_path = args.out  # fallback: relative to cwd

with open(out_path, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2, ensure_ascii=False)

# ─────────────────────────── console summary ─────────────────────
W = 56
print(f"\n{'─'*W}")
print(f"  BASELINE RESULTS  —  {args.model}  (temp={args.temperature})")
print(f"{'─'*W}")
print(f"  {'Metric':<35} {'Value':>10}")
print(f"  {'─'*33} {'─'*8}")

rows_summary = [
    ("Valid JSON Rate",           f"{valid_json_rate:6.1f} %"),
    ("Exact Key+Value Match",     f"{exact_match_rate:6.1f} %"),
    ("",                          ""),
    ("Refusal Precision",         f"{refusal_precision:6.1f} %"),
    ("Refusal Recall",            f"{refusal_recall:6.1f} %"),
    ("Refusal F1",                f"{refusal_f1:6.1f} %"),
    ("",                          ""),
    ("GT Refusal Rows",           f"{n_gt_refusal:>10}"),
    ("Predicted Refusals",        f"{n_pred_refusal:>10}"),
    ("True Positive Refusals",    f"{n_true_pos:>10}"),
    ("",                          ""),
    ("Avg Latency / prompt",      f"{avg_latency:6.0f} ms"),
    ("Avg Tokens/sec",            f"{avg_tps:7.1f} t/s"),
    ("Total Rows",                f"{n_total:>10}"),
]

for label, value in rows_summary:
    if label == "":
        print()
    else:
        print(f"  {label:<35} {value:>10}")

print(f"\n{'─'*W}")
print(f"  Report saved → {out_path}")
print(f"{'─'*W}\n")
