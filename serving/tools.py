"""
serving/tools.py
================
Stage 5: Controlled Python tool registry and end-to-end tool-execution workflow.

Only explicitly registered, deterministic Python handlers can execute after strict
Pydantic v2 schema validation. Never executes arbitrary code, shell commands, or SQL,
and never fabricates live external API responses.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from serving.ollama_client import OllamaInferenceClient
from serving.schemas import (
    CalculatorParams,
    GetWeatherParams,
    SearchDatabaseParams,
)
from serving.validator import (
    MAX_ALLOWED_RETRIES,
    format_pydantic_errors,
    generate_and_validate,
)


class ToolExecutionError(RuntimeError):
    """Raised when a registered tool fails cleanly during controlled execution."""


class ToolProviderNotConfiguredError(ToolExecutionError):
    """Raised when a tool requires an external provider/API that is not configured."""


WeatherProvider = Callable[[str, str | None], dict[str, Any]]

DEFAULT_DATABASE_RECORDS: tuple[dict[str, Any], ...] = (
    {
        "id": "rec-001",
        "title": "Qwen2.5-3B-Instruct QLoRA SFT V1",
        "category": "model",
        "summary": "4-bit NF4 QLoRA adapter (r=16, alpha=32) achieving 100% valid JSON and 96% exact match on frozen V1 test set.",
        "tags": ["qwen2.5", "sft", "qlora", "v1"],
    },
    {
        "id": "rec-002",
        "title": "Schema-Align SFT Q4_K_M GGUF",
        "category": "deployment",
        "summary": "Merged SFT V1 weights quantized to Q4_K_M GGUF for local Ollama serving on RTX 4050 6GB.",
        "tags": ["ollama", "gguf", "q4_k_m", "rtx4050"],
    },
    {
        "id": "rec-003",
        "title": "Experiment V1 Frozen Dataset",
        "category": "dataset",
        "summary": "2500 SHA-256 verified examples split 2000 train / 250 val / 250 test across tool calls, JSON extraction, and refusals.",
        "tags": ["dataset", "v1", "checksums", "split-isolation"],
    },
    {
        "id": "rec-004",
        "title": "Missing-Info Refusal Policy",
        "category": "policy",
        "summary": "Underspecified requests must return {\"error\": \"missing_info\", \"detail\": \"...\"} rather than guessing parameters.",
        "tags": ["refusal", "schema", "safety"],
    },
    {
        "id": "rec-005",
        "title": "Controlled DPO V1 Baseline",
        "category": "model",
        "summary": "Experimental DPO preference alignment over SFT V1 (349 train / 38 eval pairs); kept experimental due to row 206 truncation.",
        "tags": ["dpo", "alignment", "experimental"],
    },
)

_ARITHMETIC_OPS: dict[str, Callable[[float, float], float]] = {
    "add": operator.add,
    "subtract": operator.sub,
    "multiply": operator.mul,
    "divide": operator.truediv,
}


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """Definition of a single registered backend tool."""

    name: str
    description: str
    args_schema: type[BaseModel]
    handler: Callable[[Any], dict[str, Any]]


class ToolExecutionResult(BaseModel):
    """Structured outcome from ToolRegistry.execute()."""

    model_config = ConfigDict(extra="forbid")

    success: bool
    status: Literal[
        "executed",
        "unknown_tool",
        "invalid_arguments",
        "provider_not_configured",
        "execution_failed",
    ]
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: dict[str, Any] | None = None
    errors: list[str] = Field(default_factory=list)


class ToolWorkflowResult(BaseModel):
    """End-to-end result distinguishing normal outputs, valid tool runs, invalid calls, and execution failures."""

    model_config = ConfigDict(extra="forbid")

    success: bool
    outcome_type: Literal[
        "normal_response",
        "valid_tool_call_executed",
        "invalid_tool_call",
        "tool_execution_failure",
    ]
    model_output: dict[str, Any] | None = None
    tool_result: ToolExecutionResult | None = None
    errors: list[str] = Field(default_factory=list)
    retry_count: int = Field(ge=0, le=MAX_ALLOWED_RETRIES)
    latency_ms: float = Field(ge=0.0)


def _execute_calculator(args: CalculatorParams) -> dict[str, Any]:
    op_fn = _ARITHMETIC_OPS.get(args.operation)
    if op_fn is None:
        raise ToolExecutionError(f"Unsupported operation: {args.operation!r}")
    if args.operation == "divide" and args.b == 0:
        raise ToolExecutionError("Division by zero is not allowed.")
    value = op_fn(float(args.a), float(args.b))
    return {
        "operation": args.operation,
        "a": args.a,
        "b": args.b,
        "result": round(value, 10) if isinstance(value, float) else value,
    }


def _make_weather_handler(
    weather_provider: WeatherProvider | None = None,
) -> Callable[[GetWeatherParams], dict[str, Any]]:
    def _execute_get_weather(args: GetWeatherParams) -> dict[str, Any]:
        if weather_provider is None:
            raise ToolProviderNotConfiguredError(
                "Weather provider is not configured. No external weather API credentials or provider supplied."
            )
        return weather_provider(args.location, args.unit)

    return _execute_get_weather


def _make_database_search_handler(
    records: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None = None,
) -> Callable[[SearchDatabaseParams], dict[str, Any]]:
    dataset = tuple(dict(r) for r in (records if records is not None else DEFAULT_DATABASE_RECORDS))

    def _execute_search_database(args: SearchDatabaseParams) -> dict[str, Any]:
        terms = [t for t in args.query.lower().split() if t]
        matches: list[dict[str, Any]] = []
        for record in dataset:
            if args.category is not None:
                rec_cat = str(record.get("category", "")).lower()
                if rec_cat != args.category.lower():
                    continue
            searchable = " ".join(
                [
                    str(record.get("id", "")),
                    str(record.get("title", "")),
                    str(record.get("category", "")),
                    str(record.get("summary", "")),
                    " ".join(str(tag) for tag in record.get("tags", [])),
                ]
            ).lower()
            score = sum(1 for term in terms if term in searchable)
            if score > 0:
                matches.append({"score": score, "record": dict(record)})

        matches.sort(key=lambda item: (-item["score"], str(item["record"].get("id", ""))))
        limited = [item["record"] for item in matches[: args.limit]]
        return {
            "query": args.query,
            "category": args.category,
            "limit": args.limit,
            "total_matches": len(matches),
            "results": limited,
        }

    return _execute_search_database


class ToolRegistry:
    """Allowlist-only registry mapping validated tool names to deterministic Python handlers."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if not spec.name.strip():
            raise ValueError("Tool name must be non-empty.")
        if spec.name in self._tools:
            raise ValueError(f"Tool {spec.name!r} is already registered.")
        self._tools[spec.name] = spec

    def has_tool(self, tool_name: str) -> bool:
        return tool_name in self._tools

    def get(self, tool_name: str) -> ToolSpec | None:
        return self._tools.get(tool_name)

    def list_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "name": spec.name,
                "description": spec.description,
                "parameters_schema": spec.args_schema.model_json_schema(),
            }
            for spec in self._tools.values()
        ]

    def execute(self, tool_name: str, arguments: dict[str, Any]) -> ToolExecutionResult:
        if not isinstance(tool_name, str) or not tool_name.strip():
            return ToolExecutionResult(
                success=False,
                status="unknown_tool",
                tool_name=str(tool_name),
                errors=["Tool name must be a non-empty string."],
            )

        spec = self._tools.get(tool_name)
        if spec is None:
            return ToolExecutionResult(
                success=False,
                status="unknown_tool",
                tool_name=tool_name,
                errors=[f"Tool {tool_name!r} is not registered."],
            )

        if not isinstance(arguments, dict):
            return ToolExecutionResult(
                success=False,
                status="invalid_arguments",
                tool_name=tool_name,
                errors=["Tool arguments must be a JSON object."],
            )

        try:
            validated_args = spec.args_schema.model_validate(arguments)
        except ValidationError as exc:
            return ToolExecutionResult(
                success=False,
                status="invalid_arguments",
                tool_name=tool_name,
                errors=format_pydantic_errors(exc),
            )

        dumped_args = validated_args.model_dump()
        try:
            output = spec.handler(validated_args)
            return ToolExecutionResult(
                success=True,
                status="executed",
                tool_name=tool_name,
                arguments=dumped_args,
                result=output,
                errors=[],
            )
        except ToolProviderNotConfiguredError as exc:
            return ToolExecutionResult(
                success=False,
                status="provider_not_configured",
                tool_name=tool_name,
                arguments=dumped_args,
                errors=[str(exc)],
            )
        except ToolExecutionError as exc:
            return ToolExecutionResult(
                success=False,
                status="execution_failed",
                tool_name=tool_name,
                arguments=dumped_args,
                errors=[str(exc)],
            )
        except Exception:
            return ToolExecutionResult(
                success=False,
                status="execution_failed",
                tool_name=tool_name,
                arguments=dumped_args,
                errors=[f"Tool {tool_name!r} failed during execution."],
            )


def create_default_tool_registry(
    *,
    weather_provider: WeatherProvider | None = None,
    database_records: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None = None,
) -> ToolRegistry:
    """Create the standard Stage 5 tool registry (`calculator`, `get_weather`, `search_database`)."""
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="calculator",
            description="Safely perform deterministic arithmetic (add, subtract, multiply, divide).",
            args_schema=CalculatorParams,
            handler=_execute_calculator,
        )
    )
    registry.register(
        ToolSpec(
            name="get_weather",
            description="Retrieve current weather via an explicitly configured weather provider.",
            args_schema=GetWeatherParams,
            handler=_make_weather_handler(weather_provider=weather_provider),
        )
    )
    registry.register(
        ToolSpec(
            name="search_database",
            description="Search the configured local read-only project dataset records.",
            args_schema=SearchDatabaseParams,
            handler=_make_database_search_handler(records=database_records),
        )
    )
    return registry


def _extract_tool_invocation(output: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """Extract (tool_name, arguments) if validated output is a synthetic or Hermes tool call."""
    if "tool" in output and "parameters" in output:
        return str(output["tool"]), dict(output["parameters"])
    if "name" in output and "arguments" in output and isinstance(output.get("arguments"), dict):
        return str(output["name"]), dict(output["arguments"])
    return None


def run_tool_workflow(
    client: OllamaInferenceClient,
    registry: ToolRegistry,
    user_prompt: str,
    *,
    schema: str | type[BaseModel] | None = None,
    system_prompt: str | None = None,
    max_retries: int = MAX_ALLOWED_RETRIES,
) -> ToolWorkflowResult:
    """
    Execute the controlled Stage 5 pipeline:
    User request -> Ollama (Stage 3) -> Pydantic v2 validation (Stage 4) -> ToolRegistry lookup & execution.
    """
    gen_res = generate_and_validate(
        client=client,
        user_prompt=user_prompt,
        schema=schema,
        system_prompt=system_prompt,
        max_retries=max_retries,
    )

    if not gen_res.success or gen_res.output is None:
        return ToolWorkflowResult(
            success=False,
            outcome_type="invalid_tool_call",
            model_output=None,
            tool_result=None,
            errors=gen_res.errors,
            retry_count=gen_res.retry_count,
            latency_ms=gen_res.latency_ms,
        )

    invocation = _extract_tool_invocation(gen_res.output)
    if invocation is None:
        return ToolWorkflowResult(
            success=True,
            outcome_type="normal_response",
            model_output=gen_res.output,
            tool_result=None,
            errors=[],
            retry_count=gen_res.retry_count,
            latency_ms=gen_res.latency_ms,
        )

    tool_name, tool_args = invocation
    tool_res = registry.execute(tool_name, tool_args)

    if tool_res.success:
        return ToolWorkflowResult(
            success=True,
            outcome_type="valid_tool_call_executed",
            model_output=gen_res.output,
            tool_result=tool_res,
            errors=[],
            retry_count=gen_res.retry_count,
            latency_ms=gen_res.latency_ms,
        )

    if tool_res.status in {"unknown_tool", "invalid_arguments"}:
        return ToolWorkflowResult(
            success=False,
            outcome_type="invalid_tool_call",
            model_output=gen_res.output,
            tool_result=tool_res,
            errors=tool_res.errors,
            retry_count=gen_res.retry_count,
            latency_ms=gen_res.latency_ms,
        )

    return ToolWorkflowResult(
        success=False,
        outcome_type="tool_execution_failure",
        model_output=gen_res.output,
        tool_result=tool_res,
        errors=tool_res.errors,
        retry_count=gen_res.retry_count,
        latency_ms=gen_res.latency_ms,
    )
