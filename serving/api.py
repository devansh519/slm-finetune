"""
serving/api.py
==============
Stage 6: FastAPI HTTP integration exposing health checks, structured generation,
Pydantic v2 schema validation, and controlled backend tool execution.

Routing and HTTP request/response handling are kept strictly separate from
Stage 3 (Ollama inference), Stage 4 (Pydantic validation), and Stage 5 (tool execution).

Local startup:
    uvicorn serving.api:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass, field
from typing import Any

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import AliasChoices, BaseModel, ConfigDict, Field

from serving.ollama_client import OllamaConfig, OllamaInferenceClient
from serving.schemas import StrictNonEmptyStr, resolve_schema_target
from serving.tools import ToolExecutionResult, ToolRegistry, create_default_tool_registry
from serving.validator import (
    MAX_ALLOWED_RETRIES,
    generate_and_validate,
    validate_json_response,
)


@dataclass(frozen=True, slots=True)
class ApiSettings:
    """Configurable server host/port and runtime settings."""

    host: str = field(default_factory=lambda: os.environ.get("SERVING_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: int(os.environ.get("SERVING_PORT", "8000")))
    title: str = "Schema-Align SLM Serving API"
    version: str = "0.1.0"


# ---------------------------------------------------------------------------
# Request & Response Models (Pydantic v2)
# ---------------------------------------------------------------------------


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    api_status: str
    ollama_available: bool
    model_available: bool
    model_name: str


class GenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: StrictNonEmptyStr = Field(
        validation_alias=AliasChoices("prompt", "user_prompt"),
    )
    schema_name: str | None = Field(
        default=None,
        validation_alias=AliasChoices("schema_name", "schema_id", "task"),
    )
    system_prompt: str | None = None
    max_retries: int = Field(default=MAX_ALLOWED_RETRIES, ge=0, le=MAX_ALLOWED_RETRIES)


class GenerateResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    success: bool
    validated_output: dict[str, Any] | None = None
    validation_errors: list[str] = Field(default_factory=list)
    retry_count: int = Field(ge=0, le=MAX_ALLOWED_RETRIES)
    latency_ms: float = Field(ge=0.0)
    schema_name: str | None = None


class ValidateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    payload: dict[str, Any] | str
    schema_name: str | None = Field(
        default=None,
        validation_alias=AliasChoices("schema_name", "schema_id", "task"),
    )


class ValidateResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    valid: bool
    schema_name: str | None = None
    validated_output: dict[str, Any] | None = None
    errors: list[str] = Field(default_factory=list)


class ToolExecuteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_name: StrictNonEmptyStr = Field(
        validation_alias=AliasChoices("tool_name", "tool", "name"),
    )
    arguments: dict[str, Any] = Field(default_factory=dict)


_TOOL_STATUS_TO_HTTP: dict[str, int] = {
    "executed": 200,
    "unknown_tool": 404,
    "invalid_arguments": 422,
    "provider_not_configured": 503,
    "execution_failed": 400,
}


# ---------------------------------------------------------------------------
# FastAPI App Factory
# ---------------------------------------------------------------------------


def create_app(
    *,
    ollama_client: OllamaInferenceClient | None = None,
    tool_registry: ToolRegistry | None = None,
    settings: ApiSettings | None = None,
) -> FastAPI:
    """Create a FastAPI app wired to Stage 3 inference, Stage 4 validation, and Stage 5 tools."""
    cfg = settings or ApiSettings()
    client = ollama_client or OllamaInferenceClient(OllamaConfig())
    registry = tool_registry or create_default_tool_registry()

    api = FastAPI(title=cfg.title, version=cfg.version)
    api.state.ollama_client = client
    api.state.tool_registry = registry
    api.state.settings = cfg

    @api.exception_handler(Exception)
    async def _unhandled_exception_handler(_request: Request, _exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error."},
        )

    @api.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        ollama_ok = client.is_running()
        model_ok = client.is_model_available() if ollama_ok else False
        return HealthResponse(
            api_status="ok",
            ollama_available=ollama_ok,
            model_available=model_ok,
            model_name=client.config.model,
        )

    @api.post(
        "/generate",
        response_model=GenerateResponse,
        responses={400: {"model": GenerateResponse}, 422: {"model": GenerateResponse}, 503: {"model": GenerateResponse}},
    )
    def generate(req: GenerateRequest) -> JSONResponse:
        if req.schema_name is not None:
            try:
                resolve_schema_target(req.schema_name)
            except (ValueError, TypeError) as exc:
                body = GenerateResponse(
                    success=False,
                    validated_output=None,
                    validation_errors=[str(exc)],
                    retry_count=0,
                    latency_ms=0.0,
                )
                return JSONResponse(status_code=400, content=body.model_dump())

        res = generate_and_validate(
            client=client,
            user_prompt=req.prompt,
            schema=req.schema_name,
            system_prompt=req.system_prompt,
            max_retries=req.max_retries,
        )
        body = GenerateResponse(
            success=res.success,
            validated_output=res.output,
            validation_errors=res.errors,
            retry_count=res.retry_count,
            latency_ms=res.latency_ms,
            schema_name=res.schema_name,
        )
        if res.success:
            status_code = 200
        elif res.error_type in {"connection", "model_not_found"}:
            status_code = 503
        else:
            status_code = 422
        return JSONResponse(status_code=status_code, content=body.model_dump())

    @api.post(
        "/validate",
        response_model=ValidateResponse,
        responses={400: {"model": ValidateResponse}},
    )
    def validate_payload(req: ValidateRequest) -> JSONResponse:
        if req.schema_name is not None:
            try:
                resolve_schema_target(req.schema_name)
            except (ValueError, TypeError) as exc:
                body = ValidateResponse(
                    valid=False,
                    schema_name=req.schema_name,
                    validated_output=None,
                    errors=[str(exc)],
                )
                return JSONResponse(status_code=400, content=body.model_dump())

        raw_str = json.dumps(req.payload, ensure_ascii=False) if isinstance(req.payload, dict) else req.payload
        res = validate_json_response(raw_str, schema=req.schema_name)
        body = ValidateResponse(
            valid=res.is_valid,
            schema_name=res.schema_name,
            validated_output=res.data,
            errors=res.errors,
        )
        return JSONResponse(status_code=200, content=body.model_dump())

    @api.post(
        "/tools/execute",
        response_model=ToolExecutionResult,
        responses={
            400: {"model": ToolExecutionResult},
            404: {"model": ToolExecutionResult},
            422: {"model": ToolExecutionResult},
            503: {"model": ToolExecutionResult},
        },
    )
    def execute_tool(req: ToolExecuteRequest) -> JSONResponse:
        result = registry.execute(req.tool_name, req.arguments)
        status_code = _TOOL_STATUS_TO_HTTP.get(result.status, 400)
        return JSONResponse(status_code=status_code, content=result.model_dump())

    return api


app = create_app()


def main() -> None:
    defaults = ApiSettings()
    parser = argparse.ArgumentParser(description="Run Schema-Align SLM FastAPI server.")
    parser.add_argument("--host", default=defaults.host)
    parser.add_argument("--port", type=int, default=defaults.port)
    args = parser.parse_args()
    uvicorn.run("serving.api:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
