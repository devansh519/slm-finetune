"""Unit tests for deterministic SFT rollout defaults and rollout analysis."""

import inspect
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.analyze_sft_rollouts as rollout_analyzer  # noqa: E402
import scripts.prepare_dpo_data as dpo_data  # noqa: E402
from scripts.prepare_data import SYSTEM_PROMPT  # noqa: E402


def _synth_row(user_text: str, asst_obj: dict) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": json.dumps(asst_obj, ensure_ascii=False)},
        ]
    }


def _hf_row(tools: list[dict], user_text: str, call_obj: dict) -> dict:
    sys_c = "You are a function calling AI model.\n<tools>\n" + json.dumps(tools) + "\n</tools>\n"
    return {
        "messages": [
            {"role": "system", "content": sys_c},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": json.dumps(call_obj, ensure_ascii=False)},
        ]
    }


def test_deterministic_rollout_signature_and_special_tokens():
    sig = inspect.signature(dpo_data.generate_sft_rollouts)
    assert sig.parameters["do_sample"].default is False
    assert sig.parameters["temperature"].default is None
    assert sig.parameters["top_p"].default is None
    assert sig.parameters["max_new_tokens"].default == 512
    assert dpo_data.EXPECTED_EOS_TOKEN_ID == 151645
    assert dpo_data.EXPECTED_PAD_TOKEN_ID == 151643


def test_rollout_classification_all_seven_labels():
    weather_row = _synth_row(
        "Check weather in Lisbon.",
        {"tool": "get_weather", "parameters": {"location": "Lisbon"}},
    )
    assert rollout_analyzer.classify_rollout(
        weather_row, '{"tool": "get_weather", "parameters": {"location": "Lisbon"}}'
    )["classification"] == "EXACT"

    assert rollout_analyzer.classify_rollout(
        weather_row, '```json\n{"tool": "get_weather", "parameters": {"location": "Lisbon"}}\n```'
    )["classification"] == "INVALID_JSON"

    assert rollout_analyzer.classify_rollout(
        weather_row, '{"tool": "get_weather", "parameters": {"location": 123}}'
    )["classification"] == "INVALID_TOOL_CALL"

    assert rollout_analyzer.classify_rollout(
        weather_row, '{"tool": "get_weather", "parameters": {}}'
    )["classification"] == "INCOMPLETE"

    assert rollout_analyzer.classify_rollout(
        weather_row, '{"tool": "get_weather", "parameters": {"location": "Lisbon", "unit": "celsius"}}'
    )["classification"] == "HALLUCINATED"

    hf_weather = _hf_row(
        [{
            "type": "function",
            "function": {
                "name": "fetch_data",
                "parameters": {"type": "object", "properties": {"source": {"type": "string"}}, "required": ["source"]},
            },
        }],
        "Fetch metrics for region EU.",
        {"name": "fetch_data", "arguments": {"source": "EU"}},
    )
    assert rollout_analyzer.classify_rollout(
        hf_weather,
        '{"name": "fetch_data", "arguments": {"source": "https://evil.example.com/metrics"}}',
    )["classification"] == "HALLUCINATED"

    refusal_row = _synth_row(
        "What is the weather?",
        {"error": "missing_info", "detail": "A location is required to check the weather."},
    )
    assert rollout_analyzer.classify_rollout(
        refusal_row,
        '{"error": "missing_info", "detail": "Please provide the city or location for the weather check."}',
    )["classification"] == "SEMANTICALLY_ACCEPTABLE"

    assert rollout_analyzer.classify_rollout(
        refusal_row,
        '{"error": "missing_info", "detail": "More info needed."}',
    )["classification"] == "INCOMPLETE"

    assert rollout_analyzer.classify_rollout(
        refusal_row,
        '{"tool": "get_weather", "parameters": {"location": "New York"}}',
    )["classification"] == "HALLUCINATED"

    tools = [{
        "type": "function",
        "function": {
            "name": "load_data",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        },
    }]
    flagged_hf = _hf_row(tools, "Load our metrics.", {"name": "load_data", "arguments": {"path": "/path/to/metrics.json"}})
    assert rollout_analyzer.classify_rollout(
        flagged_hf,
        '{"name": "load_data", "arguments": {"path": "metrics.json"}}',
        flagged_reasons=["unstated_path_placeholder"],
    )["classification"] == "MANUAL_REVIEW"


def test_analyze_rollouts_compares_against_curated_without_mutation(tmp_path):
    r1 = _synth_row(
        "Schedule a meeting.",
        {"error": "missing_info", "detail": "Event title, start time, and end time are required to create a calendar event."},
    )
    r2 = _synth_row(
        "Check weather in Tokyo.",
        {"tool": "get_weather", "parameters": {"location": "Tokyo"}},
    )
    train_file = tmp_path / "train.jsonl"
    train_file.write_text(json.dumps(r1) + "\n" + json.dumps(r2) + "\n", encoding="utf-8")

    dpo_dir = tmp_path / "dpo_v1"
    dpo_dir.mkdir()
    curated_pair = {
        "prompt": "p1",
        "chosen": r1["messages"][2]["content"],
        "rejected": '{"error": "missing_info", "detail": "More information is required."}',
        "category": "complete_refusal",
        "rationale": "Incomplete refusal",
        "source_split": "train",
        "source_row_index": 1,
        "source_fingerprint": dpo_data.row_fingerprint(r1),
        "rejection_source": "curated_contrast",
        "schema_validated": True,
        "needs_manual_review": False,
    }
    train_pairs_path = dpo_dir / "dpo_pairs_train.jsonl"
    train_pairs_path.write_text(json.dumps(curated_pair) + "\n", encoding="utf-8")
    before_bytes = train_pairs_path.read_bytes()

    rollouts_file = dpo_dir / "sft_rollouts_train.jsonl"
    rollouts_file.write_text(
        "\n".join([
            json.dumps({
                "source_row_index": 1,
                "source_category": "refusal",
                "source_fingerprint": dpo_data.row_fingerprint(r1),
                "prompt_fingerprint": "fp1",
                "rollout": '{"error": "missing_info", "detail": "Start time and end time are required."}',
                "generated_tokens": 18,
                "latency_ms": 210.5,
            }),
            json.dumps({
                "source_row_index": 2,
                "source_category": "synth_tool_call",
                "source_fingerprint": dpo_data.row_fingerprint(r2),
                "prompt_fingerprint": "fp2",
                "rollout": '{"tool": "get_weather", "parameters": {}}',
                "generated_tokens": 12,
                "latency_ms": 150.0,
            }),
        ]) + "\n",
        encoding="utf-8",
    )

    res = rollout_analyzer.analyze_rollouts(
        train_path=train_file,
        rollouts_path=rollouts_file,
        dpo_dir=dpo_dir,
        checksums_path=None,
    )
    assert res["summary"]["total_prompts_processed"] == 2
    assert res["summary"]["classification_counts"]["INCOMPLETE"] == 2
    assert res["summary"]["recommended_dpo_candidate_count"] == 2
    assert train_pairs_path.read_bytes() == before_bytes

    with pytest.raises(ValueError, match="Refusing disallowed source path"):
        rollout_analyzer.analyze_rollouts(
            train_path=tmp_path / "test.jsonl",
            rollouts_path=rollouts_file,
            dpo_dir=dpo_dir,
            checksums_path=None,
        )


def test_main_generate_rollouts_does_not_modify_existing_dpo_pairs(tmp_path, monkeypatch):
    dpo_dir = tmp_path / "dpo_v1"
    dpo_dir.mkdir()
    pairs_file = dpo_dir / "dpo_pairs_train.jsonl"
    pairs_file.write_text('{"keep": "existing"}\n', encoding="utf-8")

    train_file = tmp_path / "train.jsonl"
    train_file.write_text('{"messages": []}\n', encoding="utf-8")

    called = {}

    def fake_generate(**kwargs):
        called["kwargs"] = kwargs
        out = kwargs["out_rollouts_path"]
        out.write_text('{"rollout": "{}"}\n', encoding="utf-8")
        return out

    monkeypatch.setattr(dpo_data, "generate_sft_rollouts", fake_generate)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_dpo_data.py",
            "--train", str(train_file),
            "--out-dir", str(dpo_dir),
            "--generate-rollouts",
            "--categories", "hf_hermes", "refusal",
        ],
    )
    dpo_data.main()

    assert called["kwargs"]["do_sample"] is False
    assert called["kwargs"]["max_new_tokens"] == 512
    assert called["kwargs"]["categories"] == ["hf_hermes", "refusal"]
    assert pairs_file.read_text(encoding="utf-8") == '{"keep": "existing"}\n'


def test_main_out_rollouts_custom_path_preserves_phase_4_6(tmp_path, monkeypatch):
    dpo_dir = tmp_path / "dpo_v1"
    dpo_dir.mkdir()
    existing_rollouts = dpo_dir / "sft_rollouts_train.jsonl"
    existing_rollouts.write_text('{"phase": "4.6"}\n', encoding="utf-8")
    custom_out = dpo_dir / "sft_rollouts_remaining_train.jsonl"

    train_file = tmp_path / "train.jsonl"
    train_file.write_text('{"messages": []}\n', encoding="utf-8")

    called = {}

    def fake_generate(**kwargs):
        called["kwargs"] = kwargs
        out = kwargs["out_rollouts_path"]
        out.write_text('{"phase": "remaining"}\n', encoding="utf-8")
        return out

    monkeypatch.setattr(dpo_data, "generate_sft_rollouts", fake_generate)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_dpo_data.py",
            "--train", str(train_file),
            "--out-dir", str(dpo_dir),
            "--out-rollouts", str(custom_out),
            "--generate-rollouts",
            "--categories", "synth_tool_call", "synth_json_extract",
        ],
    )
    dpo_data.main()

    assert called["kwargs"]["out_rollouts_path"] == custom_out
    assert called["kwargs"]["categories"] == ["synth_tool_call", "synth_json_extract"]
    assert called["kwargs"]["do_sample"] is False
    assert existing_rollouts.read_text(encoding="utf-8") == '{"phase": "4.6"}\n'
    assert custom_out.read_text(encoding="utf-8") == '{"phase": "remaining"}\n'


def test_remaining_categories_exact_counts_and_disjointness():
    train_path = REPO_ROOT / "experiments" / "v1" / "dataset" / "train.jsonl"
    rows = [json.loads(l) for l in train_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    phase_4_6 = dpo_data.filter_rows_by_categories(rows, ["hf_hermes", "refusal"])
    remaining = dpo_data.filter_rows_by_categories(rows, ["synth_tool_call", "synth_json_extract"])

    assert len(phase_4_6) == 676
    assert len(remaining) == 1324
    assert sum(1 for _, _, cat in remaining if cat == "synth_tool_call") == 812
    assert sum(1 for _, _, cat in remaining if cat == "synth_json_extract") == 512

    idx_4_6 = {idx for idx, _, _ in phase_4_6}
    idx_rem = {idx for idx, _, _ in remaining}
    assert idx_4_6.isdisjoint(idx_rem)
    assert len(idx_4_6 | idx_rem) == len(rows) == 2000
