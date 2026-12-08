"""Unit tests for Stage 2 local GGUF evaluation via Ollama (`eval/evaluate_gguf_ollama.py`)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.evaluate_gguf_ollama import (  # noqa: E402
    DEFAULT_OLLAMA_MODEL,
    build_gguf_results_and_comparison,
    build_ollama_chat_payload,
    check_outputs_not_existing,
    compute_decode_tokens_per_sec,
    evaluate_ollama_model,
    guard_gguf_output_path,
    main as gguf_eval_main,
    render_gguf_comparison_markdown,
    run_warmup,
    verify_ollama_model_installed,
)
from eval.evaluate_hf import (  # noqa: E402
    aggregate_metrics,
    classify_test_row,
    compute_category_breakdown,
    load_and_verify_test_rows,
    score_row,
)


def _sample_test_rows() -> list[dict[str, Any]]:
    hf_tools = json.dumps(
        [
            {
                "type": "function",
                "function": {
                    "name": "get_stock",
                    "parameters": {
                        "type": "object",
                        "properties": {"ticker": {"type": "string"}},
                        "required": ["ticker"],
                    },
                },
            }
        ]
    )
    return [
        # 1. synth_json_extract
        {
            "messages": [
                {"role": "system", "content": "You are a precise tool-calling assistant."},
                {"role": "user", "content": "Vendor Acme, amount $42.5."},
                {"role": "assistant", "content": '{"vendor": "Acme", "amount": 42.5}'},
            ]
        },
        # 2. synth_tool_call
        {
            "messages": [
                {"role": "system", "content": "You are a precise tool-calling assistant."},
                {"role": "user", "content": "Check weather in Nairobi."},
                {"role": "assistant", "content": '{"tool": "get_weather", "parameters": {"location": "Nairobi"}}'},
            ]
        },
        # 3. hf_hermes
        {
            "messages": [
                {"role": "system", "content": f"You are a function calling AI model.\n<tools>{hf_tools}</tools>"},
                {"role": "user", "content": "Look up AAPL stock price."},
                {"role": "assistant", "content": '{"name": "get_stock", "arguments": {"ticker": "AAPL"}}'},
            ]
        },
        # 4. refusal
        {
            "messages": [
                {"role": "system", "content": "You are a precise tool-calling assistant."},
                {"role": "user", "content": "Book a flight to Cape Town."},
                {"role": "assistant", "content": '{"error": "missing_info", "detail": "Origin and date are required."}'},
            ]
        },
    ]


def test_frozen_dataset_path_and_checksum_guards(tmp_path: Path) -> None:
    for bad in ("train.jsonl", "val.jsonl", "train_sft.jsonl", "val_sft.jsonl"):
        with pytest.raises(ValueError, match="non-test split"):
            load_and_verify_test_rows(tmp_path / bad, checksums_path=None, expected_count=1)

    # Tampered test file must fail SHA-256 verification
    fake_test = tmp_path / "test.jsonl"
    fake_test.write_text('{"messages": []}\n', encoding="utf-8")
    fake_chk = tmp_path / "checksums.sha256"
    wrong_digest = hashlib.sha256(b"original").hexdigest()
    fake_chk.write_text(f"{wrong_digest}  {fake_test.resolve().as_posix()}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        load_and_verify_test_rows(fake_test, checksums_path=fake_chk, expected_count=1)

    # Real frozen V1 test split passes integrity check with 250 rows
    rows, digest = load_and_verify_test_rows()
    assert len(rows) == 250
    assert digest == "5073903043296699942be06b68cb17b916a1eb9aae2305b0670a214c7f326e04"


def test_output_path_and_overwrite_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for protected in (
        REPO_ROOT / "experiments" / "v1" / "dataset" / "out.json",
        REPO_ROOT / "experiments" / "sft_v1" / "out.json",
        REPO_ROOT / "experiments" / "dpo_v1" / "out.json",
        REPO_ROOT / "eval" / "results_base.json",
        REPO_ROOT / "eval" / "results_base_v1.json",
        REPO_ROOT / "eval" / "results_sft_v1.json",
        REPO_ROOT / "eval" / "comparison_v1.md",
        REPO_ROOT / "eval" / "results_dpo_v1.json",
        REPO_ROOT / "eval" / "model_comparison_v1.md",
    ):
        with pytest.raises(ValueError):
            guard_gguf_output_path(protected)

    out_json = tmp_path / "results_sft_gguf_v1.json"
    out_md = tmp_path / "comparison_gguf_v1.md"
    out_json.write_text("{}", encoding="utf-8")

    with pytest.raises(FileExistsError, match="--overwrite"):
        check_outputs_not_existing([out_json, out_md], overwrite=False)
    check_outputs_not_existing([out_json, out_md], overwrite=True)

    monkeypatch.setattr(
        sys,
        "argv",
        ["evaluate_gguf_ollama.py", "--out-json", str(out_json), "--out-md", str(out_md)],
    )
    with pytest.raises(FileExistsError, match="--overwrite"):
        gguf_eval_main()


def test_verify_ollama_model_installed() -> None:
    seen_urls: list[str] = []

    def ok_get(url: str, timeout: float) -> dict[str, Any]:
        seen_urls.append(url)
        return {"models": [{"name": "qwen2.5:3b"}, {"name": DEFAULT_OLLAMA_MODEL}]}

    models = verify_ollama_model_installed(base_url="http://127.0.0.1:11434", get_json_fn=ok_get)
    assert seen_urls == ["http://127.0.0.1:11434/api/tags"]
    assert DEFAULT_OLLAMA_MODEL in models

    with pytest.raises(LookupError, match=DEFAULT_OLLAMA_MODEL):
        verify_ollama_model_installed(get_json_fn=lambda u, t: {"models": [{"name": "qwen2.5:3b"}]})

    with pytest.raises(ValueError, match="Malformed"):
        verify_ollama_model_installed(get_json_fn=lambda u, t: {"unexpected": []})

    def unreachable(u: str, t: float) -> dict[str, Any]:
        raise OSError("connection refused")

    with pytest.raises(ConnectionError, match="Cannot reach Ollama"):
        verify_ollama_model_installed(get_json_fn=unreachable)


def test_payload_format_warmup_exclusion_and_throughput() -> None:
    rows = _sample_test_rows()
    calls: list[tuple[str, dict[str, Any]]] = []

    def fake_post(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        calls.append((url, payload))
        if len(calls) == 1:
            return {
                "message": {"role": "assistant", "content": '{"status": "ready"}'},
                "eval_count": 6,
                "eval_duration": 100_000_000,
                "prompt_eval_count": 20,
                "prompt_eval_duration": 50_000_000,
            }
        idx = len(calls) - 2
        gt = rows[idx]["messages"][-1]["content"]
        return {
            "message": {"role": "assistant", "content": gt},
            "eval_count": 20,
            "eval_duration": 250_000_000,  # 20 / 0.25s = 80.0 t/s
            "prompt_eval_count": 40,
            "prompt_eval_duration": 100_000_000,
        }

    warmup = run_warmup(post_json_fn=fake_post)
    assert warmup["executed"] is True
    assert warmup["scored"] is False
    assert warmup["succeeded"] is True
    assert warmup["decode_tokens_per_sec"] == 60.0

    eval_res = evaluate_ollama_model(rows, post_json_fn=fake_post, progress_every=0)
    assert len(calls) == 1 + len(rows)
    assert len(eval_res["rows"]) == len(rows)

    for url, payload in calls[1:]:
        assert url == "http://127.0.0.1:11434/api/chat"
        assert "tools" not in payload
        assert payload["stream"] is False
        assert payload["model"] == DEFAULT_OLLAMA_MODEL
        assert payload["options"] == {"temperature": 0.0, "seed": 42, "num_predict": 512}

    # Verify prompt messages[:-1] were passed verbatim with no added system prompt
    assert calls[1][1]["messages"] == rows[0]["messages"][:-1]
    assert calls[3][1]["messages"] == rows[2]["messages"][:-1]

    # Warm-up tokens (6 eval, 20 prompt) must NOT be counted in evaluation totals
    m = eval_res["metrics"]
    assert m["total_generated_tokens"] == 80
    assert m["total_prompt_tokens"] == 160
    assert m["avg_decode_tokens_per_sec"] == 80.0
    assert m["overall_decode_tokens_per_sec"] == 80.0
    assert m["throughput_metric"] == "decode_only_eval_count_over_eval_duration"
    assert compute_decode_tokens_per_sec(0, 1000) == 0.0
    assert compute_decode_tokens_per_sec(10, 0) == 0.0


def test_scoring_parity_with_hf_helpers_and_refusals() -> None:
    rows = _sample_test_rows()
    # 0: valid + EM (dict key order swapped -> still EM)
    # 1: wrapped in markdown fence -> invalid raw JSON -> EM False
    # 2: valid JSON wrong arg -> schema valid False / EM False
    # 3: false negative refusal? No, pred is refusal with different detail -> valid JSON, EM False, TP refusal
    fake_outputs = [
        '{"amount": 42.5, "vendor": "Acme"}',
        '```json\n{"tool": "get_weather", "parameters": {"location": "Nairobi"}}\n```',
        '{"name": "get_stock", "arguments": {"wrong": "AAPL"}}',
        '{"error": "missing_info", "detail": "Departure and date needed."}',
    ]

    def fake_post(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        idx = fake_post.counter
        fake_post.counter += 1
        return {
            "message": {"role": "assistant", "content": fake_outputs[idx]},
            "eval_count": 15,
            "eval_duration": 300_000_000,
            "prompt_eval_count": 30,
            "prompt_eval_duration": 80_000_000,
        }

    fake_post.counter = 0
    eval_res = evaluate_ollama_model(rows, post_json_fn=fake_post, progress_every=0)

    # Build direct HF reference using evaluate_hf helpers
    hf_rows = [
        score_row(i, r, out, eval_res["rows"][i - 1]["latency_ms"], 50.0, 15, None)
        for i, (r, out) in enumerate(zip(rows, fake_outputs), 1)
    ]
    hf_agg = aggregate_metrics(hf_rows)
    hf_cats = compute_category_breakdown(hf_rows)

    for key in (
        "valid_json_rate_pct",
        "exact_match_rate_pct",
        "refusal_precision_pct",
        "refusal_recall_pct",
        "refusal_f1_pct",
        "n_gt_refusals",
        "n_pred_refusals",
        "n_true_positive_refusals",
        "n_false_positive_refusals",
        "n_false_negative_refusals",
    ):
        assert eval_res["metrics"][key] == hf_agg[key]

    assert eval_res["category_breakdown"] == hf_cats
    assert eval_res["metrics"]["valid_json_rate_pct"] == 75.0
    assert eval_res["metrics"]["exact_match_rate_pct"] == 25.0
    assert eval_res["metrics"]["refusal_f1_pct"] == 100.0
    assert eval_res["rows"][1]["valid_json"] is False  # fence not stripped
    assert eval_res["tool_call_metrics"]["count"] == 2
    assert eval_res["tool_call_metrics"]["schema_valid_count"] == 0


def test_api_errors_and_malformed_responses_recorded() -> None:
    rows = _sample_test_rows()
    responses: list[Any] = [
        RuntimeError("HTTP 500 Internal Server Error"),
        {"error": "model runner stopped"},
        {"unexpected": "no message object"},
        {"message": {"role": "assistant", "content": '{"error": "missing_info", "detail": "ok"}'}},
    ]

    def fake_post(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        item = responses[fake_post.idx]
        fake_post.idx += 1
        if isinstance(item, Exception):
            raise item
        return item

    fake_post.idx = 0
    eval_res = evaluate_ollama_model(rows, post_json_fn=fake_post, progress_every=0)
    assert eval_res["metrics"]["error_count"] == 3
    assert [e["row"] for e in eval_res["errors"]] == [1, 2, 3]
    assert eval_res["rows"][0]["valid_json"] is False and "HTTP 500" in str(eval_res["rows"][0]["error"])
    assert eval_res["rows"][1]["valid_json"] is False and "model runner stopped" in str(eval_res["rows"][1]["error"])
    assert eval_res["rows"][2]["valid_json"] is False and "Malformed" in str(eval_res["rows"][2]["error"])
    assert eval_res["rows"][3]["valid_json"] is True and eval_res["rows"][3]["error"] is None


def test_markdown_comparison_and_main_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = _sample_test_rows()

    # Build temporary matching baseline & HF SFT reference files
    base_json = tmp_path / "base_v1.json"
    base_rows = [
        {
            "row": i,
            "user_prompt": r["messages"][1]["content"],
            "gt": r["messages"][-1]["content"],
            "output": "{}",
            "valid_json": True,
            "exact_match": False,
            "gt_refusal": (i == 4),
            "pred_refusal": False,
            "latency_ms": 100.0,
            "tokens_per_sec": 50.0,
            "error": None,
        }
        for i, r in enumerate(rows, 1)
    ]
    base_json.write_text(
        json.dumps(
            {
                "meta": {"model": "qwen2.5:3b"},
                "metrics": {
                    "valid_json_rate_pct": 100.0,
                    "exact_match_rate_pct": 0.0,
                    "refusal_precision_pct": 0.0,
                    "refusal_recall_pct": 0.0,
                    "refusal_f1_pct": 0.0,
                    "avg_latency_ms": 100.0,
                    "avg_tokens_per_sec": 50.0,
                },
                "rows": base_rows,
            }
        ),
        encoding="utf-8",
    )

    hf_json = tmp_path / "hf_sft_v1.json"
    hf_rows = [
        score_row(i, r, r["messages"][-1]["content"], 500.0, 10.0, 20, None)
        for i, r in enumerate(rows, 1)
    ]
    hf_json.write_text(
        json.dumps(
            {
                "meta": {"model": "Qwen/Qwen2.5-3B-Instruct"},
                "hf_sft_v1": {
                    "metrics": aggregate_metrics(hf_rows),
                    "category_breakdown": compute_category_breakdown(hf_rows),
                    "rows": hf_rows,
                },
            }
        ),
        encoding="utf-8",
    )

    # Also test end-to-end main() using monkeypatched frozen loader + HTTP helpers
    monkeypatch.setattr(
        "eval.evaluate_gguf_ollama.load_and_verify_test_rows",
        lambda test_path, checksums_path, expected_count=250: (rows, "deadbeef" * 8),
    )
    monkeypatch.setattr(
        "eval.evaluate_gguf_ollama._http_get_json",
        lambda url, timeout: {"models": [{"name": DEFAULT_OLLAMA_MODEL}]},
    )
    call_idx = {"n": 0}

    def fake_post(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        n = call_idx["n"]
        call_idx["n"] += 1
        if n == 0:
            return {"message": {"content": '{"status": "ready"}'}, "eval_count": 5, "eval_duration": 100_000_000}
        gt = rows[n - 1]["messages"][-1]["content"]
        return {
            "message": {"content": gt},
            "eval_count": 20,
            "eval_duration": 200_000_000,
            "prompt_eval_count": 35,
            "prompt_eval_duration": 50_000_000,
        }

    monkeypatch.setattr("eval.evaluate_gguf_ollama._http_post_json", fake_post)

    out_json = tmp_path / "results_sft_gguf_v1.json"
    out_md = tmp_path / "comparison_gguf_v1.md"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_gguf_ollama.py",
            "--ollama-baseline",
            str(base_json),
            "--hf-sft-reference",
            str(hf_json),
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
        ],
    )
    gguf_eval_main()

    assert out_json.exists() and out_md.exists()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["meta"]["model"] == DEFAULT_OLLAMA_MODEL
    assert payload["warmup"]["scored"] is False
    assert payload["metrics"]["exact_match_rate_pct"] == 100.0
    assert payload["metrics"]["avg_decode_tokens_per_sec"] == 100.0
    assert payload["metrics"]["total_generated_tokens"] == 80
    assert len(payload["rows"]) == 4

    md = out_md.read_text(encoding="utf-8")
    assert "Same-Runtime Comparison: Ollama Base (`Q4_K_M`) vs. Ollama SFT (`Q4_K_M`)" in md
    assert "Separate Cross-Runtime Accuracy Reference: HF SFT V1" in md
    assert "Category-Wise Breakdown" in md
    assert "Decode-Only Throughput" in md
    assert "Failures, Errors & Limitations" in md
