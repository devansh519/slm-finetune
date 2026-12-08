"""Unit tests for Stage 5 (tool registry & workflow) and Stage 6 (FastAPI endpoints)."""

from __future__ import annotations

import sys
import urllib.error
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from serving import (  # noqa: E402
    ApiSettings,
    OllamaInferenceClient,
    ToolSpec,
    create_app,
    create_default_tool_registry,
    run_tool_workflow,
)
from serving.schemas import CalculatorParams  # noqa: E402


# ---------------------------------------------------------------------------
# Stage 5 — Tool Registry Tests
# ---------------------------------------------------------------------------


def test_tool_registry_lookup_and_unknown_rejection() -> None:
    registry = create_default_tool_registry()
    for name in ("calculator", "get_weather", "search_database"):
        assert registry.has_tool(name) is True
        assert registry.get(name) is not None

    listed = {item["name"] for item in registry.list_tools()}
    assert listed == {"calculator", "get_weather", "search_database"}
    assert registry.has_tool("exec_shell") is False

    unknown_res = registry.execute("exec_shell", {"cmd": "rm -rf /"})
    assert unknown_res.success is False
    assert unknown_res.status == "unknown_tool"
    assert any("not registered" in e for e in unknown_res.errors)

    with pytest.raises(ValueError, match="already registered"):
        registry.register(
            ToolSpec(
                name="calculator",
                description="duplicate",
                args_schema=CalculatorParams,
                handler=lambda a: {},
            )
        )


def test_calculator_valid_and_invalid_execution() -> None:
    registry = create_default_tool_registry()

    add_res = registry.execute("calculator", {"operation": "add", "a": 12, "b": 8.5})
    assert add_res.success is True
    assert add_res.status == "executed"
    assert add_res.result == {"operation": "add", "a": 12.0, "b": 8.5, "result": 20.5}

    div_res = registry.execute("calculator", {"operation": "divide", "a": 9, "b": 2})
    assert div_res.success is True
    assert div_res.result["result"] == 4.5

    # Invalid arguments (string operand, divide by zero, unsupported op, extra key)
    bad_type = registry.execute("calculator", {"operation": "add", "a": "12", "b": 8})
    assert bad_type.success is False and bad_type.status == "invalid_arguments"

    div_zero = registry.execute("calculator", {"operation": "divide", "a": 10, "b": 0})
    assert div_zero.success is False and div_zero.status == "invalid_arguments"

    bad_op = registry.execute("calculator", {"operation": "pow", "a": 2, "b": 3})
    assert bad_op.success is False and bad_op.status == "invalid_arguments"

    extra = registry.execute("calculator", {"operation": "add", "a": 1, "b": 2, "eval": "__import__('os')"})
    assert extra.success is False and extra.status == "invalid_arguments"


def test_weather_provider_unavailable_and_mocked_success() -> None:
    # Default registry has NO fabricated weather data
    unconfigured = create_default_tool_registry()
    res = unconfigured.execute("get_weather", {"location": "Delhi", "unit": "celsius"})
    assert res.success is False
    assert res.status == "provider_not_configured"
    assert res.result is None
    assert any("not configured" in e.lower() for e in res.errors)

    # Mocked provider succeeds deterministically
    configured = create_default_tool_registry(
        weather_provider=lambda loc, unit: {"location": loc, "unit": unit or "celsius", "temp": 24.0}
    )
    ok_res = configured.execute("get_weather", {"location": "Delhi", "unit": "celsius"})
    assert ok_res.success is True
    assert ok_res.status == "executed"
    assert ok_res.result == {"location": "Delhi", "unit": "celsius", "temp": 24.0}


def test_search_database_success_and_filtering() -> None:
    registry = create_default_tool_registry()
    res = registry.execute("search_database", {"query": "Q4_K_M Ollama", "limit": 3})
    assert res.success is True
    assert res.status == "executed"
    assert res.result["total_matches"] >= 1
    assert res.result["results"][0]["id"] == "rec-002"

    cat_res = registry.execute("search_database", {"query": "SFT", "category": "dataset", "limit": 5})
    assert cat_res.success is True
    assert all(r["category"] == "dataset" for r in cat_res.result["results"])

    empty_res = registry.execute("search_database", {"query": "DROP TABLE users;"})
    assert empty_res.success is True
    assert empty_res.result["results"] == []


# ---------------------------------------------------------------------------
# Stage 5 — End-to-End Tool Execution Workflow Tests
# ---------------------------------------------------------------------------


def test_tool_workflow_outcomes() -> None:
    registry = create_default_tool_registry()

    # 1. Valid tool-call execution
    ok_client = OllamaInferenceClient(
        post_json_fn=lambda url, payload, t: {
            "message": {"content": '{"tool": "calculator", "parameters": {"operation": "multiply", "a": 6, "b": 7}}'}
        }
    )
    ok_wf = run_tool_workflow(ok_client, registry, "Multiply 6 and 7.")
    assert ok_wf.success is True
    assert ok_wf.outcome_type == "valid_tool_call_executed"
    assert ok_wf.tool_result is not None and ok_wf.tool_result.result["result"] == 42.0

    # 2. Normal structured non-tool response
    normal_client = OllamaInferenceClient(
        post_json_fn=lambda url, payload, t: {
            "message": {"content": '{"vendor": "CloudNine", "amount": 500.0, "due_date": "2026-06-01"}'}
        }
    )
    normal_wf = run_tool_workflow(normal_client, registry, "Invoice CloudNine $500 due 2026-06-01.", schema="invoice")
    assert normal_wf.success is True
    assert normal_wf.outcome_type == "normal_response"
    assert normal_wf.tool_result is None
    assert normal_wf.model_output == {"vendor": "CloudNine", "amount": 500.0, "due_date": "2026-06-01"}

    # 3. Unregistered tool (Hermes or synthetic tool schema valid for Stage 4, not in ToolRegistry)
    unreg_client = OllamaInferenceClient(
        post_json_fn=lambda url, payload, t: {
            "message": {"content": '{"tool": "book_flight", "parameters": {"origin": "DEL", "destination": "BOM", "date": "2026-05-01"}}'}
        }
    )
    unreg_wf = run_tool_workflow(unreg_client, registry, "Book a flight.")
    assert unreg_wf.success is False
    assert unreg_wf.outcome_type == "invalid_tool_call"
    assert unreg_wf.tool_result is not None and unreg_wf.tool_result.status == "unknown_tool"

    # 4. Invalid tool arguments (fails Stage 4 validation after retries)
    bad_args_client = OllamaInferenceClient(
        post_json_fn=lambda url, payload, t: {
            "message": {"content": '{"tool": "calculator", "parameters": {"operation": "add", "a": "bad", "b": 2}}'}
        }
    )
    bad_wf = run_tool_workflow(bad_args_client, registry, "Add bad + 2.", max_retries=1)
    assert bad_wf.success is False
    assert bad_wf.outcome_type == "invalid_tool_call"
    assert bad_wf.retry_count == 1

    # 5. Tool execution failure (valid tool + valid args, weather provider not configured)
    weather_client = OllamaInferenceClient(
        post_json_fn=lambda url, payload, t: {
            "message": {"content": '{"tool": "get_weather", "parameters": {"location": "Mumbai"}}'}
        }
    )
    fail_wf = run_tool_workflow(weather_client, registry, "Weather in Mumbai.")
    assert fail_wf.success is False
    assert fail_wf.outcome_type == "tool_execution_failure"
    assert fail_wf.tool_result is not None and fail_wf.tool_result.status == "provider_not_configured"

    # Also test unexpected handler crash is caught without propagating traceback
    crash_reg = create_default_tool_registry(
        weather_provider=lambda loc, unit: (_ for _ in ()).throw(RuntimeError("secret stack detail"))
    )
    crash_wf = run_tool_workflow(weather_client, crash_reg, "Weather in Mumbai.")
    assert crash_wf.success is False
    assert crash_wf.outcome_type == "tool_execution_failure"
    assert crash_wf.tool_result is not None and crash_wf.tool_result.status == "execution_failed"
    assert "secret stack detail" not in " ".join(crash_wf.errors)


# ---------------------------------------------------------------------------
# Stage 6 — FastAPI Integration Tests
# ---------------------------------------------------------------------------


def test_fastapi_health_endpoint() -> None:
    up_client = OllamaInferenceClient(
        get_json_fn=lambda url, t: {"models": [{"name": "schema-align-sft:latest"}]}
    )
    api_up = TestClient(create_app(ollama_client=up_client, settings=ApiSettings(port=8010)))
    r1 = api_up.get("/health")
    assert r1.status_code == 200
    assert r1.json() == {
        "api_status": "ok",
        "ollama_available": True,
        "model_available": True,
        "model_name": "schema-align-sft:latest",
    }

    def down_get(url: str, t: float) -> dict[str, Any]:
        raise urllib.error.URLError("connection refused")

    down_client = OllamaInferenceClient(get_json_fn=down_get)
    api_down = TestClient(create_app(ollama_client=down_client))
    r2 = api_down.get("/health")
    assert r2.status_code == 200
    assert r2.json() == {
        "api_status": "ok",
        "ollama_available": False,
        "model_available": False,
        "model_name": "schema-align-sft:latest",
    }


def test_fastapi_generate_endpoint() -> None:
    responses = [
        '{"vendor": "Acme"}',  # fails initially
        '{"vendor": "Acme", "amount": 99.0, "due_date": "2026-07-01"}',  # succeeds on retry
    ]
    calls = {"n": 0}

    def fake_post(url: str, payload: dict[str, Any], t: float) -> dict[str, Any]:
        out = responses[calls["n"]]
        calls["n"] += 1
        return {"message": {"content": out}}

    api = TestClient(create_app(ollama_client=OllamaInferenceClient(post_json_fn=fake_post)))

    ok = api.post("/generate", json={"prompt": "Invoice Acme $99 due 2026-07-01", "schema_name": "invoice"})
    assert ok.status_code == 200
    body = ok.json()
    assert body["success"] is True
    assert body["retry_count"] == 1
    assert body["validated_output"] == {"vendor": "Acme", "amount": 99.0, "due_date": "2026-07-01"}
    assert body["validation_errors"] == []
    assert body["latency_ms"] >= 0.0

    bad_schema = api.post("/generate", json={"prompt": "hi", "schema_name": "does_not_exist"})
    assert bad_schema.status_code == 400
    assert bad_schema.json()["success"] is False

    # Validation failure after retries -> 422
    always_bad = OllamaInferenceClient(post_json_fn=lambda u, p, t: {"message": {"content": "not json"}})
    api_bad = TestClient(create_app(ollama_client=always_bad))
    fail_res = api_bad.post("/generate", json={"prompt": "Invoice X", "schema_name": "invoice", "max_retries": 1})
    assert fail_res.status_code == 422
    assert fail_res.json()["success"] is False
    assert fail_res.json()["retry_count"] == 1

    # Ollama connection error -> 503
    down_client = OllamaInferenceClient(
        post_json_fn=lambda u, p, t: (_ for _ in ()).throw(urllib.error.URLError("refused"))
    )
    api_down = TestClient(create_app(ollama_client=down_client))
    down_res = api_down.post("/generate", json={"prompt": "Invoice X", "schema_name": "invoice"})
    assert down_res.status_code == 503
    assert down_res.json()["success"] is False


def test_fastapi_validate_endpoint() -> None:
    api = TestClient(create_app())

    ok = api.post(
        "/validate",
        json={"payload": {"vendor": "Acme", "amount": 10.5, "due_date": "2026-08-01"}, "schema_name": "invoice"},
    )
    assert ok.status_code == 200
    assert ok.json()["valid"] is True
    assert ok.json()["schema_name"] == "InvoiceExtract"

    invalid = api.post(
        "/validate",
        json={"payload": '{"vendor": "Acme", "amount": "oops"}', "schema_name": "invoice"},
    )
    assert invalid.status_code == 200
    assert invalid.json()["valid"] is False
    assert len(invalid.json()["errors"]) >= 1

    unknown = api.post("/validate", json={"payload": {}, "schema_name": "nope"})
    assert unknown.status_code == 400


def test_fastapi_tools_execute_endpoint() -> None:
    api = TestClient(create_app())

    calc_ok = api.post(
        "/tools/execute",
        json={"tool_name": "calculator", "arguments": {"operation": "subtract", "a": 10, "b": 3}},
    )
    assert calc_ok.status_code == 200
    assert calc_ok.json()["success"] is True
    assert calc_ok.json()["result"]["result"] == 7.0

    db_ok = api.post(
        "/tools/execute",
        json={"tool_name": "search_database", "arguments": {"query": "frozen dataset", "limit": 2}},
    )
    assert db_ok.status_code == 200
    assert db_ok.json()["result"]["results"][0]["id"] == "rec-003"

    unknown_tool = api.post("/tools/execute", json={"tool_name": "bash", "arguments": {"cmd": "ls"}})
    assert unknown_tool.status_code == 404
    assert unknown_tool.json()["status"] == "unknown_tool"

    bad_args = api.post(
        "/tools/execute",
        json={"tool_name": "calculator", "arguments": {"operation": "divide", "a": 5, "b": 0}},
    )
    assert bad_args.status_code == 422
    assert bad_args.json()["status"] == "invalid_arguments"

    weather_unconf = api.post(
        "/tools/execute",
        json={"tool_name": "get_weather", "arguments": {"location": "Bengaluru"}},
    )
    assert weather_unconf.status_code == 503
    assert weather_unconf.json()["status"] == "provider_not_configured"
