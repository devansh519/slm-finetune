"""
tests/test_stage7_e2e.py
========================
Stage 7: Integration, FastAPI reliability, end-to-end workflow, and opt-in live tests.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from serving import (  # noqa: E402
    OllamaConfig,
    OllamaInferenceClient,
    create_app,
    create_default_tool_registry,
    run_tool_workflow,
    validate_json_response,
)


def test_all_supported_schemas_validate_and_pass_api_validate() -> None:
    """Verify every registered synthetic tool, extraction, Hermes, and refusal schema end-to-end."""
    samples: list[tuple[str, dict[str, Any]]] = [
        ("refusal", {"error": "missing_info", "detail": "Origin and date are required."}),
        ("hermes_function_call", {"name": "search_docs", "arguments": {"query": "GGUF"}}),
        ("get_weather", {"tool": "get_weather", "parameters": {"location": "Delhi", "unit": "celsius"}}),
        ("book_flight", {"tool": "book_flight", "parameters": {"origin": "DEL", "destination": "SFO", "date": "2026-06-01", "seat_class": "economy"}}),
        ("search_web", {"tool": "search_web", "parameters": {"query": "Qwen2.5 GGUF", "num_results": 3}}),
        ("send_email", {"tool": "send_email", "parameters": {"to": "a@b.com", "subject": "Hi", "body": "Hello"}}),
        ("create_calendar_event", {"tool": "create_calendar_event", "parameters": {"title": "Sync", "start_time": "2026-06-01T09:00:00", "end_time": "2026-06-01T10:00:00", "location": "Room A"}}),
        ("get_stock_price", {"tool": "get_stock_price", "parameters": {"ticker": "NVDA", "currency": "USD"}}),
        ("translate_text", {"tool": "translate_text", "parameters": {"text": "Hello", "source_language": "English", "target_language": "Spanish"}}),
        ("extract_entity", {"tool": "extract_entity", "parameters": {"text": "Ada Lovelace worked in London.", "entity_type": "person"}}),
        ("calculator", {"tool": "calculator", "parameters": {"operation": "add", "a": 3, "b": 4}}),
        ("search_database", {"tool": "search_database", "parameters": {"query": "SFT", "limit": 2}}),
        ("user_info", {"name": "Ada", "age": 36, "city": "London"}),
        ("order", {"order_id": "ORD-1", "quantity": 2, "item": "Cable"}),
        ("product", {"name": "Widget", "price": 19.99, "category": "Hardware"}),
        ("login_event", {"user": "dev", "timestamp": "2026-06-01T08:00:00Z", "ip_address": "10.0.0.1"}),
        ("appointment", {"patient": "Jane", "doctor": "Dr. Lee", "date": "2026-06-02", "time": "14:00"}),
        ("invoice", {"vendor": "CloudNine", "amount": 4173.79, "due_date": "2026-06-15"}),
        ("sensor_reading", {"device_id": "S-1", "value": 22.5, "unit": "C", "timestamp": "2026-06-01T12:00:00Z"}),
    ]

    api = TestClient(create_app())
    for schema_id, payload in samples:
        res_auto = validate_json_response(
            json.dumps(payload),
            schema=None,
        )
        assert res_auto.is_valid, f"Auto-validation failed for {schema_id}: {res_auto.errors}"

        res_explicit = validate_json_response(
            json.dumps(payload),
            schema=schema_id,
        )
        assert res_explicit.is_valid, f"Explicit validation failed for {schema_id}: {res_explicit.errors}"

        http_res = api.post("/validate", json={"payload": payload, "schema_name": schema_id})
        assert http_res.status_code == 200
        assert http_res.json()["valid"] is True


def test_e2e_workflow_retry_recovery_and_database_weather_tools() -> None:
    """E2E: User prompt -> Ollama (retry on invalid args) -> Pydantic -> Registry -> Python execution."""
    responses = [
        '{"tool": "calculator", "parameters": {"operation": "add", "a": "five", "b": 7}}',
        '{"tool": "calculator", "parameters": {"operation": "add", "a": 5, "b": 7}}',
    ]
    calls = {"n": 0}

    def retry_then_valid(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        out = responses[calls["n"]]
        calls["n"] += 1
        return {"message": {"content": out}}

    registry = create_default_tool_registry(
        weather_provider=lambda loc, unit: {"location": loc, "unit": unit or "celsius", "temperature": 21.5}
    )
    client = OllamaInferenceClient(post_json_fn=retry_then_valid)

    wf_calc = run_tool_workflow(client, registry, "Add 5 and 7.")
    assert wf_calc.success is True
    assert wf_calc.outcome_type == "valid_tool_call_executed"
    assert wf_calc.retry_count == 1
    assert wf_calc.tool_result is not None
    assert wf_calc.tool_result.result == {"operation": "add", "a": 5.0, "b": 7.0, "result": 12.0}

    # E2E search_database
    db_client = OllamaInferenceClient(
        post_json_fn=lambda u, p, t: {
            "message": {"content": '{"tool": "search_database", "parameters": {"query": "DPO", "limit": 1}}'}
        }
    )
    wf_db = run_tool_workflow(db_client, registry, "Search database for DPO baseline.")
    assert wf_db.success is True
    assert wf_db.outcome_type == "valid_tool_call_executed"
    assert wf_db.tool_result is not None
    assert wf_db.tool_result.result["results"][0]["id"] == "rec-005"

    # E2E weather with injected provider
    weather_client = OllamaInferenceClient(
        post_json_fn=lambda u, p, t: {
            "message": {"content": '{"tool": "get_weather", "parameters": {"location": "Pune", "unit": "celsius"}}'}
        }
    )
    wf_weather = run_tool_workflow(weather_client, registry, "Weather in Pune.")
    assert wf_weather.success is True
    assert wf_weather.outcome_type == "valid_tool_call_executed"
    assert wf_weather.tool_result is not None
    assert wf_weather.tool_result.result["temperature"] == 21.5

    # E2E Hermes unregistered tool rejection
    hermes_bad = OllamaInferenceClient(
        post_json_fn=lambda u, p, t: {
            "message": {"content": '{"name": "drop_database", "arguments": {"force": true}}'}
        }
    )
    wf_hermes_bad = run_tool_workflow(hermes_bad, registry, "Drop the database.")
    assert wf_hermes_bad.success is False
    assert wf_hermes_bad.outcome_type == "invalid_tool_call"
    assert wf_hermes_bad.tool_result is not None and wf_hermes_bad.tool_result.status == "unknown_tool"


def test_fastapi_e2e_generate_then_execute_and_security_boundaries() -> None:
    """Verify full API chain (/health -> /generate -> /tools/execute), strict input validation, and no traceback leaks."""
    client = OllamaInferenceClient(
        get_json_fn=lambda u, t: {"models": [{"name": "schema-align-sft:latest"}]},
        post_json_fn=lambda u, p, t: {
            "message": {"content": '{"tool": "calculator", "parameters": {"operation": "multiply", "a": 8, "b": 9}}'}
        },
    )
    api = TestClient(create_app(ollama_client=client))

    # 1. Health -> Generate -> Execute
    health = api.get("/health")
    assert health.status_code == 200 and health.json()["model_available"] is True

    gen = api.post("/generate", json={"prompt": "Multiply 8 by 9.", "schema_name": "calculator"})
    assert gen.status_code == 200
    gen_body = gen.json()
    assert gen_body["success"] is True
    tool_call = gen_body["validated_output"]

    exec_res = api.post(
        "/tools/execute",
        json={"tool_name": tool_call["tool"], "arguments": tool_call["parameters"]},
    )
    assert exec_res.status_code == 200
    assert exec_res.json()["result"]["result"] == 72.0

    # 2. Extra unexpected request keys rejected (HTTP 422)
    assert api.post("/generate", json={"prompt": "Hi", "unexpected": 1}).status_code == 422
    assert api.post("/validate", json={"payload": {}, "unexpected": 1}).status_code == 422
    assert api.post("/tools/execute", json={"tool_name": "calculator", "arguments": {}, "extra": True}).status_code == 422

    # 3. Internal handler exception must NOT leak stack trace or sensitive exception details
    faulty_registry = create_default_tool_registry(
        weather_provider=lambda loc, unit: (_ for _ in ()).throw(RuntimeError("INTERNAL_SECRET_DB_PASSWORD"))
    )
    api_fault = TestClient(create_app(ollama_client=client, tool_registry=faulty_registry))
    fault_res = api_fault.post("/tools/execute", json={"tool_name": "get_weather", "arguments": {"location": "Delhi"}})
    assert fault_res.status_code == 400
    text = fault_res.text
    assert "Traceback" not in text
    assert "INTERNAL_SECRET_DB_PASSWORD" not in text


@pytest.mark.skipif(
    os.environ.get("RUN_LIVE_OLLAMA_TESTS") != "1",
    reason="Opt-in live Ollama integration test; set RUN_LIVE_OLLAMA_TESTS=1 to run against local Ollama.",
)
def test_opt_in_live_ollama_health_and_tool_workflow() -> None:
    """Optional live smoke test executed only when RUN_LIVE_OLLAMA_TESTS=1."""
    client = OllamaInferenceClient(OllamaConfig())
    registry = create_default_tool_registry()
    api = TestClient(create_app(ollama_client=client, tool_registry=registry))

    health = api.get("/health")
    assert health.status_code == 200
    assert health.json()["ollama_available"] is True
    assert health.json()["model_available"] is True

    wf = run_tool_workflow(client, registry, "Invoice details: vendor LiveTest, amount $25.50, due date 2026-12-31.", schema="invoice")
    assert wf.success is True
    assert wf.outcome_type == "normal_response"
