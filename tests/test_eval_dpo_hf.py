"""Unit tests for Phase 6.2 controlled DPO evaluation (`eval/evaluate_dpo_hf.py`)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.evaluate_dpo_hf import (  # noqa: E402
    build_three_way_comparison,
    compute_tool_call_metrics,
    guard_dpo_eval_output_path,
    main as evaluate_dpo_main,
    render_three_way_comparison_markdown,
    verify_dpo_adapter_distinct_from_sft,
)


class _FakePeftModel:
    def __init__(self, params: dict[str, torch.Tensor]) -> None:
        self._params = params

    def named_parameters(self):
        return self._params.items()


def test_guard_dpo_eval_output_path_protects_frozen_and_historical_files(tmp_path: Path) -> None:
    for bad in (
        REPO_ROOT / "experiments" / "v1" / "dataset" / "out.json",
        REPO_ROOT / "experiments" / "sft_v1" / "results.json",
        REPO_ROOT / "experiments" / "dpo_v1" / "adapter" / "results.json",
        REPO_ROOT / "eval" / "results_sft_v1.json",
        REPO_ROOT / "eval" / "results_base_v1.json",
        REPO_ROOT / "eval" / "results_base.json",
        REPO_ROOT / "eval" / "comparison_v1.md",
    ):
        with pytest.raises(ValueError):
            guard_dpo_eval_output_path(bad)

    ok_default = REPO_ROOT / "experiments" / "dpo_v1" / "results_dpo_v1.json"
    assert guard_dpo_eval_output_path(ok_default) == ok_default
    ok_tmp = tmp_path / "results_dpo_v1.json"
    assert guard_dpo_eval_output_path(ok_tmp) == ok_tmp


def test_verify_dpo_adapter_distinct_from_sft() -> None:
    distinct_model = _FakePeftModel(
        {
            "base_model.model.layers.0.self_attn.q_proj.lora_A.sft_v1.weight": torch.zeros(4, 4),
            "base_model.model.layers.0.self_attn.q_proj.lora_A.dpo_v1.weight": torch.full((4, 4), 0.005),
        }
    )
    diff = verify_dpo_adapter_distinct_from_sft(distinct_model)
    assert diff == pytest.approx(0.005, abs=1e-6)

    identical_model = _FakePeftModel(
        {
            "base_model.model.layers.0.self_attn.q_proj.lora_A.sft_v1.weight": torch.ones(4, 4),
            "base_model.model.layers.0.self_attn.q_proj.lora_A.dpo_v1.weight": torch.ones(4, 4),
        }
    )
    with pytest.raises(AssertionError, match="ref/"):
        verify_dpo_adapter_distinct_from_sft(identical_model)

    missing_model = _FakePeftModel({"base_model.model.weight": torch.ones(2, 2)})
    with pytest.raises(RuntimeError, match="No LoRA parameters"):
        verify_dpo_adapter_distinct_from_sft(missing_model)


def test_compute_tool_call_metrics() -> None:
    hf_tools = json.dumps(
        [
            {
                "type": "function",
                "function": {
                    "name": "search_docs",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                    },
                },
            }
        ]
    )
    test_rows = [
        {
            "messages": [
                {"role": "system", "content": "You are a precise tool-calling assistant."},
                {"role": "user", "content": "Check weather in Paris, France."},
                {"role": "assistant", "content": '{"tool": "get_weather", "parameters": {"location": "Paris"}}'},
            ],
            "metadata": {"category": "synth_tool_call"},
        },
        {
            "messages": [
                {"role": "system", "content": f"You are a function calling AI model.\n<tools>{hf_tools}</tools>"},
                {"role": "user", "content": "Search docs for QLoRA config."},
                {"role": "assistant", "content": '{"name": "search_docs", "arguments": {"query": "QLoRA config"}}'},
            ],
            "metadata": {"category": "hf_hermes"},
        },
        {
            "messages": [
                {"role": "system", "content": "You are a precise tool-calling assistant."},
                {"role": "user", "content": "Return alpha=1."},
                {"role": "assistant", "content": '{"alpha": 1}'},
            ],
            "metadata": {"category": "synth_json"},
        },
    ]
    scored_rows = [
        {
            "row": 0,
            "category": "synth_tool_call",
            "valid_json": True,
            "exact_match": True,
            "output": '{"tool": "get_weather", "parameters": {"location": "Paris"}}',
        },
        {
            "row": 1,
            "category": "hf_hermes",
            "valid_json": True,
            "exact_match": False,
            "output": '{"name": "wrong_tool", "arguments": {"query": "QLoRA"}}',
        },
        {
            "row": 2,
            "category": "synth_json",
            "valid_json": True,
            "exact_match": True,
            "output": '{"alpha": 1}',
        },
    ]

    metrics = compute_tool_call_metrics(test_rows, scored_rows)
    assert metrics["count"] == 2
    assert metrics["valid_json_rate_pct"] == 100.0
    assert metrics["exact_match_count"] == 1
    assert metrics["exact_match_rate_pct"] == 50.0
    assert metrics["schema_valid_count"] == 1
    assert metrics["schema_valid_rate_pct"] == 50.0
    assert metrics["by_tool_category"]["synth_tool_call"]["schema_valid_rate_pct"] == 100.0
    assert metrics["by_tool_category"]["hf_hermes"]["schema_valid_rate_pct"] == 0.0


def test_build_three_way_comparison_and_markdown(tmp_path: Path) -> None:
    test_rows = [
        {
            "messages": [
                {"role": "system", "content": "You are a precise tool-calling assistant."},
                {"role": "user", "content": "Weather in Tokyo please."},
                {"role": "assistant", "content": '{"tool": "get_weather", "parameters": {"location": "Tokyo"}}'},
            ],
            "metadata": {"category": "synth_tool_call"},
        },
        {
            "messages": [
                {"role": "system", "content": "You are a precise tool-calling assistant."},
                {"role": "user", "content": "Book me a Mars rocket flight."},
                {"role": "assistant", "content": '{"error": "missing_info", "detail": "Unsupported"}'},
            ],
            "metadata": {"category": "refusal"},
        },
    ]

    base_res = {
        "metrics": {
            "valid_json_rate_pct": 50.0,
            "exact_match_rate_pct": 0.0,
            "refusal_precision_pct": 0.0,
            "refusal_recall_pct": 0.0,
            "refusal_f1_pct": 0.0,
            "avg_latency_ms": 200.0,
            "avg_tokens_per_sec": 15.0,
        },
        "category_breakdown": {
            "synth_tool_call": {"count": 1, "valid_json_rate_pct": 100.0, "exact_match_rate_pct": 0.0},
            "refusal": {"count": 1, "valid_json_rate_pct": 0.0, "exact_match_rate_pct": 0.0},
        },
        "runtime_gpu": {"eval_runtime_s": 2.0, "peak_vram_gb": 2.5},
        "rows": [
            {"row": 0, "category": "synth_tool_call", "user_prompt": "Weather in Tokyo please.", "valid_json": True, "exact_match": False, "output": "{}"},
            {"row": 1, "category": "refusal", "user_prompt": "Book me a Mars rocket flight.", "valid_json": False, "exact_match": False, "output": "Sorry"},
        ],
    }
    sft_res = {
        "metrics": {
            "valid_json_rate_pct": 100.0,
            "exact_match_rate_pct": 50.0,
            "refusal_precision_pct": 100.0,
            "refusal_recall_pct": 100.0,
            "refusal_f1_pct": 100.0,
            "avg_latency_ms": 180.0,
            "avg_tokens_per_sec": 18.0,
        },
        "category_breakdown": {
            "synth_tool_call": {"count": 1, "valid_json_rate_pct": 100.0, "exact_match_rate_pct": 0.0},
            "refusal": {"count": 1, "valid_json_rate_pct": 100.0, "exact_match_rate_pct": 100.0},
        },
        "runtime_gpu": {"eval_runtime_s": 1.8, "peak_vram_gb": 2.6},
        "rows": [
            {"row": 0, "category": "synth_tool_call", "user_prompt": "Weather in Tokyo please.", "valid_json": True, "exact_match": False, "output": '{"tool": "other_tool", "parameters": {}}'},
            {"row": 1, "category": "refusal", "user_prompt": "Book me a Mars rocket flight.", "valid_json": True, "exact_match": True, "output": '{"error": "missing_info", "detail": "Unsupported"}'},
        ],
    }
    dpo_res = {
        "metrics": {
            "valid_json_rate_pct": 100.0,
            "exact_match_rate_pct": 50.0,
            "refusal_precision_pct": 0.0,
            "refusal_recall_pct": 0.0,
            "refusal_f1_pct": 0.0,
            "avg_latency_ms": 175.0,
            "avg_tokens_per_sec": 19.0,
        },
        "category_breakdown": {
            "synth_tool_call": {"count": 1, "valid_json_rate_pct": 100.0, "exact_match_rate_pct": 100.0},
            "refusal": {"count": 1, "valid_json_rate_pct": 100.0, "exact_match_rate_pct": 0.0},
        },
        "runtime_gpu": {"eval_runtime_s": 1.7, "peak_vram_gb": 2.7},
        "rows": [
            {"row": 0, "category": "synth_tool_call", "user_prompt": "Weather in Tokyo please.", "valid_json": True, "exact_match": True, "output": '{"tool": "get_weather", "parameters": {"location": "Tokyo"}}'},
            {"row": 1, "category": "refusal", "user_prompt": "Book me a Mars rocket flight.", "valid_json": True, "exact_match": False, "output": '{"note": "not refusal"}'},
        ],
    }

    hist_sft = tmp_path / "hist_sft.json"
    hist_sft.write_text(json.dumps({"hf_base": {"metrics": {}}, "hf_sft_v1": {"metrics": {"exact_match_rate_pct": 96.0}}}), encoding="utf-8")

    meta = {
        "timestamp": "2026-04-20T00:00:00Z",
        "base_model": "Qwen/Qwen2.5-3B-Instruct",
        "revision": "aa8e72537993ba99e69dfaafa59ed015b17504d1",
        "sft_adapter_path": "experiments/sft_v1/adapter",
        "dpo_adapter_path": "experiments/dpo_v1/adapter",
        "dpo_vs_sft_max_weight_diff": 0.00959594,
        "data": "experiments/v1/dataset/test.jsonl",
        "n_total": 2,
        "test_sha256": "abc123",
        "quantization": "4bit_nf4",
        "compute_dtype": "float16",
        "temperature": 0.0,
        "seed": 42,
        "max_new_tokens": 512,
    }

    results_dpo, comparison = build_three_way_comparison(
        base_res, sft_res, dpo_res, test_rows, meta, historical_sft_path=hist_sft, ollama_base_path=None
    )
    assert results_dpo["meta"]["experiment"] == "dpo_v1"
    assert results_dpo["tool_call_metrics"]["schema_valid_rate_pct"] == 100.0
    assert comparison["deltas"]["dpo_vs_sft_tool_schema_valid_pct"] == 100.0
    assert comparison["category_deltas"]["synth_tool_call"]["dpo_vs_sft_exact_match_delta_pct"] == 100.0
    assert comparison["category_deltas"]["refusal"]["dpo_vs_sft_exact_match_delta_pct"] == -100.0
    assert comparison["row_level_sft_vs_dpo_changes"]["improved_exact_match_count"] == 1
    assert comparison["row_level_sft_vs_dpo_changes"]["regressed_exact_match_count"] == 1

    md = render_three_way_comparison_markdown(comparison)
    assert "Controlled Three-Way Evaluation" in md
    assert "HF Base" in md and "HF SFT V1" in md and "HF DPO V1" in md
    assert "+100.00%" in md and "-100.00%" in md


def test_cli_refuses_overwrite_without_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dpo_json = tmp_path / "results_dpo_v1.json"
    cmp_json = tmp_path / "model_comparison_v1.json"
    cmp_md = tmp_path / "model_comparison_v1.md"
    dpo_json.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_dpo_hf.py",
            "--out-dpo-json",
            str(dpo_json),
            "--out-cmp-json",
            str(cmp_json),
            "--out-cmp-md",
            str(cmp_md),
        ],
    )
    with pytest.raises(FileExistsError, match="--overwrite"):
        evaluate_dpo_main()
