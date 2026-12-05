"""Unit and isolation tests for eval/evaluate_hf.py."""

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import eval.evaluate_hf as eval_hf  # noqa: E402


def _make_test_row(user_text: str, gt_obj: dict, is_hf: bool = False) -> dict:
    sys_msg = (
        "You are a function calling AI model."
        if is_hf
        else "You are a precise tool-calling assistant."
    )
    return {
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": json.dumps(gt_obj, ensure_ascii=False)},
        ]
    }


def test_raw_json_validity_rejects_fences_and_tool_call_tags():
    assert eval_hf.try_parse('{"a": 1}') == ({"a": 1}, True)
    assert eval_hf.try_parse('```json\n{"a": 1}\n```') == (None, False)
    assert eval_hf.try_parse('<tool_call>\n{"name": "f", "arguments": {}}\n</tool_call>') == (None, False)
    assert eval_hf.try_parse('Sure! {"a": 1}') == (None, False)


def test_exact_match_and_refusal_scoring():
    row_tool = _make_test_row(
        "Weather in Tokyo?",
        {"tool": "get_weather", "parameters": {"location": "Tokyo"}},
    )
    row_refusal = _make_test_row(
        "What's the weather?",
        {"error": "missing_info", "detail": "Location is required."},
    )
    row_fenced = _make_test_row(
        "Weather in Paris?",
        {"tool": "get_weather", "parameters": {"location": "Paris"}},
    )
    row_false_refusal = _make_test_row(
        "Weather in Oslo?",
        {"tool": "get_weather", "parameters": {"location": "Oslo"}},
    )

    # Dict key order differs from gt -> still exact match
    s1 = eval_hf.score_row(
        1, row_tool,
        '{"parameters": {"location": "Tokyo"}, "tool": "get_weather"}',
        latency_ms=100.0, tokens_per_sec=50.0, generated_tokens=20,
    )
    # Valid refusal
    s2 = eval_hf.score_row(
        2, row_refusal,
        '{"error": "missing_info", "detail": "Need city."}',
        latency_ms=200.0, tokens_per_sec=40.0, generated_tokens=16,
    )
    # Fenced output -> invalid JSON, not exact match
    s3 = eval_hf.score_row(
        3, row_fenced,
        '```json\n{"tool": "get_weather", "parameters": {"location": "Paris"}}\n```',
        latency_ms=150.0, tokens_per_sec=30.0, generated_tokens=18,
    )
    # False positive refusal on answerable prompt
    s4 = eval_hf.score_row(
        4, row_false_refusal,
        '{"error": "missing_info", "detail": "Unclear."}',
        latency_ms=150.0, tokens_per_sec=40.0, generated_tokens=15,
    )

    assert s1["valid_json"] is True and s1["exact_match"] is True and s1["gt_refusal"] is False
    assert s2["valid_json"] is True and s2["exact_match"] is False and s2["gt_refusal"] is True and s2["pred_refusal"] is True
    assert s3["valid_json"] is False and s3["exact_match"] is False and s3["pred_refusal"] is False
    assert s4["valid_json"] is True and s4["gt_refusal"] is False and s4["pred_refusal"] is True

    agg = eval_hf.aggregate_metrics([s1, s2, s3, s4])
    assert agg["valid_json_rate_pct"] == 75.0
    assert agg["exact_match_rate_pct"] == 25.0
    assert agg["n_gt_refusals"] == 1
    assert agg["n_pred_refusals"] == 2
    assert agg["n_true_positive_refusals"] == 1
    assert agg["n_false_positive_refusals"] == 1
    assert agg["n_false_negative_refusals"] == 0
    assert agg["refusal_precision_pct"] == 50.0
    assert agg["refusal_recall_pct"] == 100.0
    assert agg["refusal_f1_pct"] == 66.67
    assert agg["avg_latency_ms"] == 150.0
    assert agg["avg_tokens_per_sec"] == 40.0


def test_test_set_isolation_and_frozen_artifact_guards(tmp_path):
    for bad in ["train.jsonl", "val.jsonl", "train_sft.jsonl", "val_sft.jsonl"]:
        with pytest.raises(ValueError, match="non-test split"):
            eval_hf.guard_only_test_path(tmp_path / bad)

    # Refuse overwriting frozen V1 artifacts or baseline JSONs
    with pytest.raises(ValueError, match="frozen Experiment V1"):
        eval_hf.guard_safe_output_path(REPO_ROOT / "experiments" / "v1" / "dataset" / "test.jsonl")
    with pytest.raises(ValueError, match="protected baseline"):
        eval_hf.guard_safe_output_path(REPO_ROOT / "eval" / "results_base_v1.json")
    with pytest.raises(ValueError, match="protected baseline"):
        eval_hf.guard_safe_output_path(REPO_ROOT / "eval" / "results_base.json")

    # Verify frozen V1 test.jsonl passes checksum, 250-row count, and uniqueness
    rows, digest = eval_hf.load_and_verify_test_rows()
    assert len(rows) == 250
    assert len(digest) == 64

    # Duplicate row detection in test loader
    dup_file = tmp_path / "test.jsonl"
    dup_row = json.dumps(_make_test_row("Hi?", {"a": 1}))
    dup_file.write_text(dup_row + "\n" + dup_row + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate rows"):
        eval_hf.load_and_verify_test_rows(dup_file, checksums_path=None, expected_count=2)


def test_comparison_markdown_separates_hf_controlled_and_ollama_baseline(tmp_path):
    dummy_row = _make_test_row("Weather in Tokyo?", {"tool": "get_weather", "parameters": {"location": "Tokyo"}})
    s_base = eval_hf.score_row(1, dummy_row, '{"foo": "bar"}', 120.0, 40.0, 10)
    s_sft = eval_hf.score_row(1, dummy_row, '{"tool": "get_weather", "parameters": {"location": "Tokyo"}}', 110.0, 45.0, 12)

    report = {
        "meta": {
            "experiment": "sft_v1",
            "base_model": "Qwen/Qwen2.5-3B-Instruct",
            "revision": "aa8e72537993ba99e69dfaafa59ed015b17504d1",
            "adapter_path": "experiments/sft_v1/adapter",
            "data": "experiments/v1/dataset/test.jsonl",
            "test_sha256": "abc123" * 10,
            "timestamp": "2026-12-04T00:00:00+00:00",
            "n_total": 1,
            "temperature": 0.0,
            "seed": 42,
            "max_new_tokens": 512,
            "quantization": "4bit_nf4",
            "compute_dtype": "float16",
        },
        "hf_base": {
            "metrics": eval_hf.aggregate_metrics([s_base]),
            "category_breakdown": eval_hf.compute_category_breakdown([s_base]),
            "rows": [s_base],
        },
        "hf_sft_v1": {
            "metrics": eval_hf.aggregate_metrics([s_sft]),
            "category_breakdown": eval_hf.compute_category_breakdown([s_sft]),
            "rows": [s_sft],
        },
        "ollama_base_v1_reference": {
            "metrics": {
                "valid_json_rate_pct": 81.2,
                "exact_match_rate_pct": 0.0,
                "refusal_precision_pct": 36.71,
                "refusal_recall_pct": 87.88,
                "refusal_f1_pct": 51.79,
                "avg_latency_ms": 3046.4,
                "avg_tokens_per_sec": 64.11,
            }
        },
    }

    j_path, m_path = eval_hf.save_reports(report, tmp_path / "results_sft_v1.json", tmp_path / "comparison_v1.md")
    md_text = m_path.read_text(encoding="utf-8")
    assert j_path.exists()
    assert "Controlled Hugging Face Comparison" in md_text
    assert "Original Deployment Baseline Reference (Ollama `Q4_K_M`" in md_text
    assert "Q4_K_M" in md_text
    assert "+100.00%" in md_text


def test_resolve_device_map_and_inference_invariants():
    assert eval_hf.resolve_device_map(cuda_available=True) == {"": 0}
    assert eval_hf.resolve_device_map(cuda_available=False) == "auto"

    # Evaluation parameters & pinned model/revision must remain unchanged
    assert eval_hf.DEFAULT_BASE_MODEL == "Qwen/Qwen2.5-3B-Instruct"
    assert eval_hf.DEFAULT_REVISION == "aa8e72537993ba99e69dfaafa59ed015b17504d1"
    assert eval_hf.DEFAULT_SEED == 42
    assert eval_hf.DEFAULT_TEMPERATURE == 0.0
    assert eval_hf.DEFAULT_MAX_NEW_TOKENS == 512

    src = (REPO_ROOT / "eval" / "evaluate_hf.py").read_text(encoding="utf-8")
    for marker in ["[BOOT]", "[DATA]", "[RUNTIME]", "[TOKENIZER]", "[MODEL]", "[BASE]", "[ADAPTER]", "[SFT]", "[REPORT]", "[DONE]"]:
        assert marker in src


def test_notebook_eval_cell_streams_subprocess_output():
    nb = json.loads((REPO_ROOT / "notebooks" / "01_sft_training.ipynb").read_text(encoding="utf-8"))
    eval_cells = [
        "".join(c.get("source", []))
        for c in nb["cells"]
        if c.get("cell_type") == "code"
        and "evaluate_hf.py" in "".join(c.get("source", []))
        and "subprocess.Popen" in "".join(c.get("source", []))
    ]
    assert len(eval_cells) == 1
    cell_src = eval_cells[0]
    assert "stdout=subprocess.PIPE" in cell_src
    assert "stderr=subprocess.STDOUT" in cell_src
    assert "process.stdout.readline" in cell_src
    assert "del globals()[var_name]" in cell_src

