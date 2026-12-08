"""Focused unit tests for Stage 3 (Ollama inference layer) and Stage 4 (Pydantic v2 validation)."""

from __future__ import annotations

import json
import socket
import sys
import urllib.error
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from serving import (  # noqa: E402
    DEFAULT_SYSTEM_PROMPT,
    HermesFunctionCall,
    InvoiceExtract,
    OllamaConfig,
    OllamaConnectionError,
    OllamaInferenceClient,
    OllamaModelNotFoundError,
    OllamaResponseError,
    OllamaTimeoutError,
    RefusalResponse,
    SCHEMA_REGISTRY,
    extract_json_text,
    format_chat_messages,
    generate_and_validate,
    get_json_schema,
    validate_json_response,
)


def test_ollama_availability_and_unavailable_handling() -> None:
    cfg = OllamaConfig(model="schema-align-sft:latest")

    client_ok = OllamaInferenceClient(
        config=cfg,
        get_json_fn=lambda url, timeout: {"models": [{"name": "schema-align-sft:latest"}, {"name": "qwen2.5:3b"}]},
    )
    assert client_ok.is_running() is True
    assert client_ok.is_model_available() is True
    assert "schema-align-sft:latest" in client_ok.ensure_model_available()

    client_missing = OllamaInferenceClient(
        config=cfg,
        get_json_fn=lambda url, timeout: {"models": [{"name": "qwen2.5:3b"}]},
    )
    assert client_missing.is_running() is True
    assert client_missing.is_model_available() is False
    with pytest.raises(OllamaModelNotFoundError, match="schema-align-sft:latest"):
        client_missing.ensure_model_available()

    def down_get(url: str, timeout: float) -> dict[str, Any]:
        raise urllib.error.URLError("connection refused")

    client_down = OllamaInferenceClient(config=cfg, get_json_fn=down_get)
    assert client_down.is_running() is False
    assert client_down.is_model_available() is False
    with pytest.raises(OllamaConnectionError):
        client_down.ensure_model_available()


def test_ollama_successful_generation_prompt_formatting_and_latency() -> None:
    captured: list[tuple[str, dict[str, Any]]] = []

    def ok_post(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        captured.append((url, payload))
        return {
            "message": {"role": "assistant", "content": '{"vendor": "Acme", "amount": 99.5, "due_date": "2025-05-01"}'},
            "eval_count": 24,
            "eval_duration": 300_000_000,
            "prompt_eval_count": 48,
            "prompt_eval_duration": 50_000_000,
        }

    client = OllamaInferenceClient(post_json_fn=ok_post)
    gen = client.generate_from_prompt("Invoice from Acme for $99.50 due 2025-05-01.")
    assert len(captured) == 1
    url, payload = captured[0]
    assert url == "http://127.0.0.1:11434/api/chat"
    assert payload["model"] == "schema-align-sft:latest"
    assert payload["stream"] is False
    assert payload["options"] == {"temperature": 0.0, "seed": 42, "num_predict": 512, "num_ctx": 4096}
    assert payload["messages"] == [
        {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
        {"role": "user", "content": "Invoice from Acme for $99.50 due 2025-05-01."},
    ]
    assert gen.latency_ms >= 0.0
    assert gen.eval_count == 24
    assert gen.decode_tokens_per_sec == 80.0
    assert gen.extracted_json_text == '{"vendor": "Acme", "amount": 99.5, "due_date": "2025-05-01"}'


def test_ollama_empty_timeout_and_malformed_server_responses() -> None:
    client_empty = OllamaInferenceClient(
        post_json_fn=lambda url, payload, t: {"message": {"role": "assistant", "content": "   "}}
    )
    with pytest.raises(OllamaResponseError, match="empty response"):
        client_empty.generate(format_chat_messages("Hello"))

    client_bad_payload = OllamaInferenceClient(
        post_json_fn=lambda url, payload, t: {"unexpected": 123}
    )
    with pytest.raises(OllamaResponseError, match="missing message.content"):
        client_bad_payload.generate(format_chat_messages("Hello"))

    def timeout_post(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        raise socket.timeout("timed out")

    client_timeout = OllamaInferenceClient(post_json_fn=timeout_post)
    with pytest.raises(OllamaTimeoutError, match="timed out"):
        client_timeout.generate(format_chat_messages("Hello"))


def test_extract_json_text_and_pydantic_v2_json_schemas() -> None:
    raw = '{"tool": "get_weather", "parameters": {"location": "Tokyo"}}'
    assert extract_json_text(raw) == raw
    assert extract_json_text(f"```json\n{raw}\n```") == raw
    assert extract_json_text(f"Sure, here is the JSON:\n{raw}\nDone.") == raw
    assert extract_json_text('{"tool": "get_weather"') == '{"tool": "get_weather"'
    assert extract_json_text("I cannot answer that.") is None
    assert extract_json_text("   ") is None

    for name in ("refusal", "get_weather", "invoice", "hermes_function_call"):
        assert name in SCHEMA_REGISTRY
        js = get_json_schema(name)
        assert isinstance(js, dict)
        assert js.get("type") == "object" or "$defs" in js


def test_validate_json_response_valid_and_error_cases() -> None:
    # Valid across refusal, synthetic tool call, Hermes call, and JSON extraction
    ok_refusal = validate_json_response('{"error": "missing_info", "detail": "Origin is required."}', RefusalResponse)
    assert ok_refusal.is_valid and ok_refusal.data == {"error": "missing_info", "detail": "Origin is required."}

    ok_tool = validate_json_response('{"tool": "book_flight", "parameters": {"origin": "DEL", "destination": "SFO", "date": "2026-01-10", "seat_class": "business"}}')
    assert ok_tool.is_valid and ok_tool.schema_name == "BookFlightCall"

    ok_hermes = validate_json_response('{"name": "search_docs", "arguments": {"query": "QLoRA"}}', HermesFunctionCall)
    assert ok_hermes.is_valid and ok_hermes.data == {"name": "search_docs", "arguments": {"query": "QLoRA"}}

    ok_invoice = validate_json_response('{"vendor": "DesignHub", "amount": 1200, "due_date": "2026-03-01"}', InvoiceExtract)
    assert ok_invoice.is_valid and ok_invoice.data == {"vendor": "DesignHub", "amount": 1200.0, "due_date": "2026-03-01"}

    # Malformed JSON
    bad_json = validate_json_response('{"vendor": "DesignHub", "amount": 1200')
    assert not bad_json.is_valid and "Malformed JSON" in bad_json.errors[0]

    # Missing required field
    missing_field = validate_json_response('{"vendor": "DesignHub", "amount": 1200}', "invoice")
    assert not missing_field.is_valid
    assert any("due_date" in e and "missing" in e for e in missing_field.errors)

    # Incorrect field type (string instead of float; bool instead of int)
    wrong_type = validate_json_response('{"vendor": "DesignHub", "amount": "1200", "due_date": "2026-03-01"}', "invoice")
    assert not wrong_type.is_valid
    assert any("amount" in e and "float_type" in e for e in wrong_type.errors)

    bool_as_int = validate_json_response('{"name": "Ada", "age": true, "city": "London"}', "user_info")
    assert not bool_as_int.is_valid
    assert any("age" in e and "int_type" in e for e in bool_as_int.errors)

    # Unexpected extra field
    extra_field = validate_json_response(
        '{"vendor": "DesignHub", "amount": 50.0, "due_date": "2026-03-01", "currency": "USD"}',
        "invoice",
    )
    assert not extra_field.is_valid
    assert any("extra_forbidden" in e for e in extra_field.errors)

    # Invalid enum / domain invariant (calendar end_time <= start_time)
    bad_enum = validate_json_response('{"tool": "get_weather", "parameters": {"location": "Paris", "unit": "kelvin"}}')
    assert not bad_enum.is_valid and any("unit" in e for e in bad_enum.errors)

    bad_cal = validate_json_response(
        '{"tool": "create_calendar_event", "parameters": {"title": "Sync", "start_time": "2026-01-01T11:00:00", "end_time": "2026-01-01T10:00:00"}}'
    )
    assert not bad_cal.is_valid and any("end_time" in e for e in bad_cal.errors)


def test_generate_and_validate_succeeds_after_retry_and_includes_feedback() -> None:
    seen_prompts: list[list[dict[str, str]]] = []
    responses = [
        '{"vendor": "Acme", "amount": "bad_price"}',  # attempt 0: wrong type + missing due_date
        '{"vendor": "Acme", "amount": 250.5, "due_date": "2026-04-15"}',  # retry 1: valid
    ]

    def fake_post(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        idx = len(seen_prompts)
        seen_prompts.append(payload["messages"])
        return {"message": {"role": "assistant", "content": responses[idx]}}

    client = OllamaInferenceClient(post_json_fn=fake_post)
    result = generate_and_validate(client, "Invoice Acme $250.50 due 2026-04-15", schema="invoice")

    assert result.success is True
    assert result.retry_count == 1
    assert result.attempts == 2
    assert result.errors == []
    assert result.output == {"vendor": "Acme", "amount": 250.5, "due_date": "2026-04-15"}
    assert result.latency_ms >= 0.0

    # Retry prompt must include validation errors and schema feedback
    assert len(seen_prompts) == 2
    retry_feedback = seen_prompts[1][-1]["content"]
    assert "amount" in retry_feedback and "due_date" in retry_feedback
    assert "Expected JSON Schema" in retry_feedback


def test_generate_and_validate_stops_after_max_retries_and_no_retry_on_connection_error() -> None:
    calls = {"n": 0}

    def always_bad_post(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        calls["n"] += 1
        return {"message": {"role": "assistant", "content": '{"vendor": "Acme"}'}}

    client = OllamaInferenceClient(post_json_fn=always_bad_post)
    res = generate_and_validate(client, "Invoice Acme", schema="invoice", max_retries=2)
    assert res.success is False
    assert res.output is None
    assert res.retry_count == 2
    assert res.attempts == 3
    assert calls["n"] == 3
    assert any("amount" in e for e in res.errors)

    with pytest.raises(ValueError, match="max_retries"):
        generate_and_validate(client, "Invoice Acme", schema="invoice", max_retries=3)

    # Empty response retries up to max_retries then fails cleanly
    empty_calls = {"n": 0}

    def empty_post(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        empty_calls["n"] += 1
        return {"message": {"role": "assistant", "content": ""}}

    res_empty = generate_and_validate(OllamaInferenceClient(post_json_fn=empty_post), "Invoice Acme", schema="invoice")
    assert res_empty.success is False
    assert res_empty.retry_count == 2
    assert empty_calls["n"] == 3
    assert any("empty response" in e.lower() for e in res_empty.errors)

    # Connection failure must NOT waste retries
    conn_calls = {"n": 0}

    def conn_fail_post(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        conn_calls["n"] += 1
        raise urllib.error.URLError("connection refused")

    res_conn = generate_and_validate(OllamaInferenceClient(post_json_fn=conn_fail_post), "Invoice Acme", schema="invoice")
    assert res_conn.success is False
    assert res_conn.retry_count == 0
    assert res_conn.attempts == 1
    assert conn_calls["n"] == 1
    assert any("connect" in e.lower() for e in res_conn.errors)
