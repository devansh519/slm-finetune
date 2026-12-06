"""Unit and regression tests for scripts/prepare_dpo_data.py."""

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.prepare_dpo_data as dpo_data  # noqa: E402
from scripts.prepare_data import SYSTEM_PROMPT  # noqa: E402
from tests.test_sft_preprocessing import MockQwenTokenizer  # noqa: E402


def _synth_tool_row(user_text: str, tool_obj: dict) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": json.dumps(tool_obj, ensure_ascii=False)},
        ]
    }


def _hf_row(tools_list: list[dict], user_text: str, call_obj: dict) -> dict:
    sys_msg = (
        "You are a function calling AI model.\n<tools>\n"
        + json.dumps(tools_list)
        + "\n</tools>\n"
    )
    return {
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": json.dumps(call_obj, ensure_ascii=False)},
        ]
    }


def test_json_parsing_requires_raw_object():
    assert dpo_data.parse_json_object('{"tool": "get_weather"}')[1] is True
    assert dpo_data.parse_json_object('```json\n{"tool": "get_weather"}\n```')[1] is False
    assert dpo_data.parse_json_object('<tool_call>\n{"name": "f"}\n</tool_call>')[1] is False
    assert dpo_data.parse_json_object('[1, 2, 3]')[1] is False


def test_tool_schema_validation_synthetic_and_hf():
    row_flight = _synth_tool_row(
        "I need a business class flight from JFK to LHR on 2025-05-10.",
        {"tool": "book_flight", "parameters": {"origin": "JFK", "destination": "LHR", "date": "2025-05-10", "seat_class": "business"}},
    )
    assert dpo_data.validate_tool_call_schema(row_flight, row_flight["messages"][2]["content"]) == (True, "ok")
    assert dpo_data.validate_tool_call_schema(
        row_flight,
        json.dumps({"tool": "book_flight", "parameters": {"origin": "JFK", "destination": "LHR", "date": "2025-05-10"}}),
    )[0] is False
    assert dpo_data.validate_tool_call_schema(
        row_flight,
        json.dumps({"tool": "book_flight", "parameters": {"origin": "JFK", "destination": "LHR", "date": "2025-05-10", "seat_class": "business", "extra": 1}}),
    )[0] is False

    tools = [{
        "type": "function",
        "function": {
            "name": "generate_basic_auth_header",
            "parameters": {
                "type": "object",
                "properties": {"username": {"type": "string"}, "password": {"type": "string"}},
                "required": ["username", "password"],
            },
        },
    }]
    row_hf = _hf_row(tools, "User u1 pass p1", {"name": "generate_basic_auth_header", "arguments": {"username": "u1", "password": "p1"}})
    assert dpo_data.validate_tool_call_schema(row_hf, row_hf["messages"][2]["content"]) == (True, "ok")
    assert dpo_data.validate_tool_call_schema(
        row_hf,
        json.dumps({"name": "generate_basic_auth_header", "arguments": {"username": "u1"}}),
    )[0] is False
    assert dpo_data.validate_tool_call_schema(
        row_hf,
        json.dumps({"name": "generate_basic_auth_header", "arguments": {"username": "u1", "password": "p1", "endpoint": "https://x"}}),
    )[0] is False


def test_refusal_required_field_coverage():
    assert dpo_data.validate_refusal_required_fields(
        "Schedule a meeting.",
        "Event title, start time, and end time are required to create a calendar event.",
    )[0] is True
    # Missing 'title'
    assert dpo_data.validate_refusal_required_fields(
        "Schedule a meeting.",
        "Start time and end time are required.",
    )[0] is False
    # Missing 'recurrence'
    assert dpo_data.validate_refusal_required_fields(
        "Create a recurring meeting.",
        "Event title, start time, and end time are required.",
    )[0] is False
    # Missing 'date'
    assert dpo_data.validate_refusal_required_fields(
        "Book a business class flight to Montreal.",
        "Origin airport is required.",
    )[0] is False


def test_chosen_rejected_inequality_and_validation():
    row = _synth_tool_row(
        "What's the weather like in Tokyo?",
        {"tool": "get_weather", "parameters": {"location": "Tokyo"}},
    )
    tok = MockQwenTokenizer()
    prompt = tok.apply_chat_template(row["messages"][:-1], tokenize=False, add_generation_prompt=True)

    # Canonically identical (only key order differs) -> must fail validation
    identical_rec = {
        "prompt": prompt,
        "chosen": '{"tool": "get_weather", "parameters": {"location": "Tokyo"}}',
        "rejected": '{"parameters": {"location": "Tokyo"}, "tool": "get_weather"}',
        "category": "tool_call_correctness",
        "rationale": "Duplicate test",
        "source_split": "train",
        "source_row_index": 1,
        "source_fingerprint": dpo_data.row_fingerprint(row),
        "rejection_source": "curated_contrast",
        "schema_validated": True,
        "needs_manual_review": False,
    }
    ok, errs = dpo_data.validate_preference_record(identical_rec, row)
    assert ok is False
    assert any("canonically identical" in e for e in errs)


def test_unsupported_fabrication_detection_and_manual_review_exclusion(tmp_path):
    assert "unstated_path_placeholder" in dpo_data.detect_unsupported_fabrication(
        "Process my battery metrics data.",
        '{"name": "f", "arguments": {"data": "/path/to/battery.json"}}',
        is_hf_hermes=True,
    )
    assert "unstated_url" in dpo_data.detect_unsupported_fabrication(
        "Check order ORD123.",
        '{"name": "f", "arguments": {"url": "https://evil.example.org/x"}}',
        is_hf_hermes=True,
    )

    tools = [{
        "type": "function",
        "function": {
            "name": "forecast_storage",
            "parameters": {"type": "object", "properties": {"data": {"type": "string"}}, "required": ["data"]},
        },
    }]
    ambiguous_row = _hf_row(
        tools,
        "Forecast storage from our metrics.",
        {"name": "forecast_storage", "arguments": {"data": "/path/to/metrics.json"}},
    )
    clean_row = _synth_tool_row(
        "Book me a flight from JFK to LHR on 2025-05-10.",
        {"tool": "book_flight", "parameters": {"origin": "JFK", "destination": "LHR", "date": "2025-05-10"}},
    )
    refusal_row = _synth_tool_row(
        "Schedule a meeting.",
        {"error": "missing_info", "detail": "Event title, start time, and end time are required to create a calendar event."},
    )

    train_file = tmp_path / "train.jsonl"
    train_file.write_text(
        "\n".join(json.dumps(r) for r in [ambiguous_row, clean_row, refusal_row]) + "\n",
        encoding="utf-8",
    )

    res = dpo_data.build_preference_dataset(
        train_path=train_file,
        checksums_path=None,
        tokenizer=MockQwenTokenizer(),
    )
    # Ambiguous HF row must be flagged & excluded from accepted pairs
    assert res["manifest"]["counts"]["manual_review_flagged_excluded"] == 1
    assert res["manifest"]["counts"]["accepted_total"] == 2
    for rec in res["train_pairs"] + res["eval_pairs"]:
        assert rec["needs_manual_review"] is False
        assert rec["source_row_index"] != 1


def test_duplicate_prompt_rejection_and_split_isolation():
    pairs = [
        {"prompt": f"prompt_{i}", "chosen": '{"a": 1}', "rejected": '{"a": 2}'}
        for i in range(10)
    ]
    tr, ev = dpo_data.split_dpo_pairs(pairs, seed=42, train_frac=0.9)
    assert len(tr) == 9 and len(ev) == 1
    assert not ({r["prompt"] for r in tr} & {r["prompt"] for r in ev})

    with pytest.raises(ValueError, match="Duplicate prompt"):
        dpo_data.split_dpo_pairs(pairs + [pairs[0]], seed=42, train_frac=0.9)


def test_path_isolation_and_source_provenance(tmp_path):
    for bad in ["val.jsonl", "test.jsonl", "results_sft_v1.json", "results_base_v1.json"]:
        with pytest.raises(ValueError, match="Refusing disallowed source path"):
            dpo_data.guard_only_train_path(tmp_path / bad)

    with pytest.raises(ValueError, match="Refusing disallowed source path"):
        dpo_data.guard_only_train_path(REPO_ROOT / "experiments" / "pre_fix_backup" / "train.jsonl")

    # Verify rollouts file ingestion sets rejection_source='sft_rollout'
    row = _synth_tool_row(
        "What's the weather like in Nairobi?",
        {"tool": "get_weather", "parameters": {"location": "Nairobi"}},
    )
    train_file = tmp_path / "train.jsonl"
    train_file.write_text(json.dumps(row) + "\n", encoding="utf-8")

    rollouts_file = tmp_path / "rollouts.jsonl"
    rollouts_file.write_text(
        json.dumps({
            "source_row_index": 1,
            "source_fingerprint": dpo_data.row_fingerprint(row),
            "rollout": '{"tool": "get_weather", "parameters": {"location": "Cairo"}}',
        }) + "\n",
        encoding="utf-8",
    )

    res = dpo_data.build_preference_dataset(
        train_path=train_file,
        checksums_path=None,
        tokenizer=MockQwenTokenizer(),
        rollouts_path=rollouts_file,
    )
    all_pairs = res["train_pairs"] + res["eval_pairs"]
    assert len(all_pairs) == 1
    rec = all_pairs[0]
    for f in dpo_data.REQUIRED_RECORD_FIELDS:
        assert f in rec
    assert rec["source_split"] == "train"
    assert rec["source_row_index"] == 1
    assert rec["source_fingerprint"] == dpo_data.row_fingerprint(row)
    assert rec["rejection_source"] == "sft_rollout"
    assert rec["schema_validated"] is True
    assert rec["needs_manual_review"] is False


def test_grounded_extraction_only_perturbs_real_filepaths():
    # Genuine filepath / data-file arguments
    assert dpo_data.is_filepath_argument("file_path", "start/HelloWorldSwing.java") is True
    assert dpo_data.is_filepath_argument("recipes_text_path", "recipes_collection.txt") is True
    assert dpo_data.is_filepath_argument("packet_data", "network_traffic_data.json") is True
    assert dpo_data.is_filepath_argument("interaction_data", "voice_logs.csv") is True

    # Non-path ordinary strings / IDs / repo names / languages
    non_paths = [
        ("model_id", "dbmdz/bert-large-cased-finetuned-conll03-english"),
        ("room_name", "FunTriviaNight"),
        ("source_language", "en"),
        ("board_name", "Q2 Marketing Campaign"),
        ("user_id", "user_123456"),
        ("order_id", "1001"),
        ("name", "web-server-vm"),
        ("hostname", "source.example.com"),
        ("detail_level", "high"),
    ]
    for key, val in non_paths:
        assert dpo_data.is_filepath_argument(key, val) is False, f"{key}={val!r} misclassified as filepath"

        tools = [{
            "type": "function",
            "function": {
                "name": "sample_tool",
                "parameters": {"type": "object", "properties": {key: {"type": "string"}}, "required": [key]},
            },
        }]
        row = _hf_row(tools, f"Run sample_tool with {val}", {"name": "sample_tool", "arguments": {key: val}})
        res = dpo_data._make_contrast_grounded_extraction(row)
        assert res is not None
        rej_text, _ = res
        assert "/path/to/" not in rej_text
        rej_obj = json.loads(rej_text)
        assert rej_obj["arguments"][key] == val

    # Genuine filepath contrast should replace the filepath field with /path/to/...
    fp_tools = [{
        "type": "function",
        "function": {
            "name": "extract_traffic_features",
            "parameters": {"type": "object", "properties": {"packet_data": {"type": "string"}}, "required": ["packet_data"]},
        },
    }]
    fp_row = _hf_row(
        fp_tools,
        "Analyze network_traffic_data.json.",
        {"name": "extract_traffic_features", "arguments": {"packet_data": "network_traffic_data.json"}},
    )
    rej_fp, _ = dpo_data._make_contrast_grounded_extraction(fp_row)
    assert json.loads(rej_fp)["arguments"]["packet_data"] == "/path/to/packet_data.json"


def test_refusal_validator_client_presentation_regression_and_full_train_sweep():
    # Row 1666 & Row 521 false-positive regression checks
    assert dpo_data.validate_refusal_required_fields(
        "Notify the team about the client presentation.",
        "At least one recipient email address is required.",
    ) == (True, "ok")

    assert dpo_data.validate_refusal_required_fields(
        "Email someone about the the client presentation issue.",
        "Recipient email address and a clear subject line are required.",
    ) == (True, "ok")

    # Genuine message to the client still requires recipient, subject, and body
    assert dpo_data.validate_refusal_required_fields(
        "Send a message to the client.",
        "Recipient email address and subject line are required.",
    )[0] is False
    assert dpo_data.validate_refusal_required_fields(
        "Send a message to the client.",
        "Recipient email address, subject, and message body are all required.",
    ) == (True, "ok")

    # Sweep all 305 refusal rows in frozen train.jsonl -> 0 failures
    train_rows = [
        json.loads(l)
        for l in (REPO_ROOT / "experiments" / "v1" / "dataset" / "train.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    refusal_rows = [r for r in train_rows if json.loads(r["messages"][2]["content"]).get("error") == "missing_info"]
    assert len(refusal_rows) == 305
    for r in refusal_rows:
        ok, msg = dpo_data.validate_refusal_required_fields(
            r["messages"][1]["content"],
            json.loads(r["messages"][2]["content"])["detail"],
        )
        assert ok, f"Unexpected refusal validation failure on {r['messages'][1]['content']!r}: {msg}"


def test_overwrite_protection_and_category_filtering(tmp_path):
    row_tool = _synth_tool_row(
        "What's the weather like in Tokyo?",
        {"tool": "get_weather", "parameters": {"location": "Tokyo"}},
    )
    row_refusal = _synth_tool_row(
        "What's the weather?",
        {"error": "missing_info", "detail": "A location is required to retrieve weather information."},
    )
    rows = [row_tool, row_refusal]

    filtered = dpo_data.filter_rows_by_categories(rows, ["refusal"])
    assert len(filtered) == 1
    assert filtered[0][0] == 2 and filtered[0][2] == "refusal"

    with pytest.raises(ValueError, match="Unknown source categories"):
        dpo_data.filter_rows_by_categories(rows, ["bad_cat"])

    # Overwrite protection in save_dpo_artifacts
    train_file = tmp_path / "train.jsonl"
    train_file.write_text(json.dumps(row_tool) + "\n" + json.dumps(row_refusal) + "\n", encoding="utf-8")
    res = dpo_data.build_preference_dataset(train_file, checksums_path=None, tokenizer=MockQwenTokenizer())
    out_dir = tmp_path / "dpo_out"
    dpo_data.save_dpo_artifacts(res, out_dir=out_dir, overwrite=False)

    with pytest.raises(FileExistsError, match="--overwrite"):
        dpo_data.save_dpo_artifacts(res, out_dir=out_dir, overwrite=False)

    # Explicit overwrite=True succeeds
    dpo_data.save_dpo_artifacts(res, out_dir=out_dir, overwrite=True)

    # Overwrite protection in generate_sft_rollouts (before CUDA check)
    rollouts_path = tmp_path / "rollouts.jsonl"
    rollouts_path.write_text("{}\n", encoding="utf-8")
    with pytest.raises(FileExistsError, match="--overwrite"):
        dpo_data.generate_sft_rollouts(
            train_path=train_file,
            out_rollouts_path=rollouts_path,
            overwrite=False,
        )
