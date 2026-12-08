"""
serving/validator.py
====================
Stage 4: Pydantic v2 structured output validation and controlled retry orchestration.

Validates JSON returned by the Ollama inference layer against project or custom
Pydantic v2 models, formats human- and model-readable error messages, and supports
bounded retry loops (maximum 2 retries after the initial attempt).
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from serving.ollama_client import (
    OllamaConnectionError,
    OllamaError,
    OllamaInferenceClient,
    OllamaModelNotFoundError,
    OllamaResponseError,
    OllamaTimeoutError,
    extract_json_text,
    format_chat_messages,
)
from serving.schemas import (
    JSON_EXTRACT_MODELS,
    TOOL_CALL_MODELS,
    HermesFunctionCall,
    RefusalResponse,
    get_json_schema,
    resolve_schema_target,
)

MAX_ALLOWED_RETRIES = 2


class ValidationResult(BaseModel):
    """Result of validating a single model response against a Pydantic v2 schema."""

    model_config = ConfigDict(extra="forbid")

    is_valid: bool
    schema_name: str | None = None
    data: dict[str, Any] | None = None
    errors: list[str] = Field(default_factory=list)
    raw_output: str = ""
    extracted_json: str | None = None


class StructuredGenerationResult(BaseModel):
    """Structured end-to-end result returned by generate_and_validate()."""

    model_config = ConfigDict(extra="forbid")

    success: bool
    output: dict[str, Any] | None = None
    errors: list[str] = Field(default_factory=list)
    retry_count: int = Field(ge=0, le=MAX_ALLOWED_RETRIES)
    latency_ms: float = Field(ge=0.0)
    attempts: int = Field(ge=1, le=MAX_ALLOWED_RETRIES + 1)
    schema_name: str | None = None
    raw_output: str | None = None
    error_type: str | None = None


def format_pydantic_errors(exc: ValidationError) -> list[str]:
    """Convert Pydantic v2 ValidationError entries into concise, clear diagnostics."""
    formatted: list[str] = []
    for err in exc.errors(include_url=False):
        loc = ".".join(str(part) for part in err.get("loc", ())) or "<root>"
        err_type = err.get("type", "validation_error")
        msg = err.get("msg", "Invalid value")
        formatted.append(f"Field '{loc}' ({err_type}): {msg}")
    return formatted


def _select_auto_schema(obj: dict[str, Any]) -> tuple[Any, str]:
    """Select the exact schema target for auto-validation when `schema` is None."""
    if "error" in obj:
        return RefusalResponse, "RefusalResponse"

    if "tool" in obj:
        tool_name = obj.get("tool")
        if isinstance(tool_name, str) and tool_name in TOOL_CALL_MODELS:
            model_cls = TOOL_CALL_MODELS[tool_name]
            return model_cls, model_cls.__name__
        known_tools = ", ".join(sorted(TOOL_CALL_MODELS.keys()))
        raise ValueError(f"Unsupported tool {tool_name!r}. Expected one of: {known_tools}")

    if "name" in obj and "arguments" in obj:
        return HermesFunctionCall, HermesFunctionCall.__name__

    # Score candidate JSON extraction models by key overlap to emit clear field errors
    obj_keys = set(obj.keys())
    best_model: type[BaseModel] | None = None
    best_score: tuple[int, int] = (-1, -999)
    for model_cls in JSON_EXTRACT_MODELS.values():
        model_keys = set(model_cls.model_fields.keys())
        overlap = len(obj_keys & model_keys)
        sym_diff = len(obj_keys ^ model_keys)
        score = (overlap, -sym_diff)
        if score > best_score:
            best_score = score
            best_model = model_cls

    if best_model is not None and best_score[0] > 0:
        return best_model, best_model.__name__

    known = ", ".join(sorted(JSON_EXTRACT_MODELS.keys()))
    raise ValueError(
        f"JSON keys {sorted(obj_keys)} do not match refusal, tool call, Hermes call, "
        f"or any known JSON extraction schema ({known})."
    )


def validate_json_response(
    raw_output: str,
    schema: str | type[BaseModel] | None = None,
    *,
    allow_extraction: bool = True,
) -> ValidationResult:
    """
    Validate raw model output as JSON against a Pydantic v2 schema.

    Detects empty responses, malformed JSON, missing required fields, invalid types,
    unexpected fields, and invalid values without raising on expected validation errors.
    """
    if not isinstance(raw_output, str) or not raw_output.strip():
        return ValidationResult(
            is_valid=False,
            errors=["Empty response: model returned no text."],
            raw_output=raw_output if isinstance(raw_output, str) else "",
        )

    candidate_text = extract_json_text(raw_output) if allow_extraction else raw_output.strip()
    if candidate_text is None:
        return ValidationResult(
            is_valid=False,
            errors=["Malformed JSON: no JSON object found in model output."],
            raw_output=raw_output,
        )

    try:
        parsed = json.loads(candidate_text)
    except json.JSONDecodeError as exc:
        return ValidationResult(
            is_valid=False,
            errors=[f"Malformed JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}"],
            raw_output=raw_output,
            extracted_json=candidate_text,
        )

    if not isinstance(parsed, dict):
        return ValidationResult(
            is_valid=False,
            errors=[f"Expected a JSON object at root, got {type(parsed).__name__}."],
            raw_output=raw_output,
            extracted_json=candidate_text,
        )

    if schema is None:
        try:
            target, schema_name = _select_auto_schema(parsed)
        except ValueError as exc:
            return ValidationResult(
                is_valid=False,
                errors=[str(exc)],
                raw_output=raw_output,
                extracted_json=candidate_text,
            )
    else:
        target = resolve_schema_target(schema)
        schema_name = target.__name__ if isinstance(target, type) else str(schema)

    try:
        if isinstance(target, type) and issubclass(target, BaseModel):
            validated = target.model_validate(parsed)
            data = validated.model_dump()
        else:
            validated = TypeAdapter(target).validate_python(parsed)
            data = validated.model_dump() if isinstance(validated, BaseModel) else dict(validated)
        return ValidationResult(
            is_valid=True,
            schema_name=schema_name,
            data=data,
            errors=[],
            raw_output=raw_output,
            extracted_json=candidate_text,
        )
    except ValidationError as exc:
        return ValidationResult(
            is_valid=False,
            schema_name=schema_name,
            errors=format_pydantic_errors(exc),
            raw_output=raw_output,
            extracted_json=candidate_text,
        )


def build_retry_messages(
    base_messages: list[dict[str, str]],
    failed_output: str | None,
    errors: list[str],
    schema: str | type[BaseModel] | None = None,
) -> list[dict[str, str]]:
    """Append concise validation feedback for a controlled corrective retry."""
    messages = [dict(m) for m in base_messages]
    if failed_output and failed_output.strip():
        messages.append({"role": "assistant", "content": failed_output.strip()})

    error_block = "\n".join(f"- {err}" for err in errors)
    schema_hint = ""
    if schema is not None:
        schema_json = json.dumps(get_json_schema(schema), ensure_ascii=False)
        schema_hint = f"\nExpected JSON Schema:\n{schema_json}"

    feedback = (
        "Your previous response failed JSON/schema validation for the following reasons:\n"
        f"{error_block}{schema_hint}\n"
        "Respond ONLY with a valid raw JSON object that fixes these errors (no prose, no markdown fences)."
    )
    messages.append({"role": "user", "content": feedback})
    return messages


def generate_and_validate(
    client: OllamaInferenceClient,
    user_prompt: str,
    *,
    schema: str | type[BaseModel] | None = None,
    system_prompt: str | None = None,
    max_retries: int = MAX_ALLOWED_RETRIES,
    allow_extraction: bool = True,
) -> StructuredGenerationResult:
    """
    Generate structured output via Ollama and validate with Pydantic v2.

    Performs up to `max_retries` corrective retries (capped at 2) only for recoverable
    output errors (empty/malformed responses, invalid JSON, schema failures, or timeouts).
    Connection and missing-model errors fail immediately without retrying.
    """
    if not (0 <= max_retries <= MAX_ALLOWED_RETRIES):
        raise ValueError(f"max_retries must be between 0 and {MAX_ALLOWED_RETRIES}, got {max_retries}.")

    base_messages = format_chat_messages(user_prompt, system_prompt=system_prompt)
    current_messages = base_messages
    total_latency_ms = 0.0
    last_raw: str | None = None
    last_errors: list[str] = []
    last_schema_name: str | None = None

    for attempt_idx in range(max_retries + 1):
        try:
            generation = client.generate(current_messages)
        except (OllamaConnectionError, OllamaModelNotFoundError) as exc:
            err_kind = "model_not_found" if isinstance(exc, OllamaModelNotFoundError) else "connection"
            return StructuredGenerationResult(
                success=False,
                output=None,
                errors=[str(exc)],
                retry_count=attempt_idx,
                latency_ms=round(total_latency_ms, 2),
                attempts=attempt_idx + 1,
                schema_name=last_schema_name,
                raw_output=last_raw,
                error_type=err_kind,
            )
        except (OllamaTimeoutError, OllamaResponseError, OllamaError) as exc:
            last_raw = None
            last_errors = [str(exc)]
            if attempt_idx >= max_retries:
                return StructuredGenerationResult(
                    success=False,
                    output=None,
                    errors=last_errors,
                    retry_count=attempt_idx,
                    latency_ms=round(total_latency_ms, 2),
                    attempts=attempt_idx + 1,
                    schema_name=last_schema_name,
                    raw_output=last_raw,
                    error_type="timeout" if isinstance(exc, OllamaTimeoutError) else "response_error",
                )
            current_messages = build_retry_messages(
                base_messages=base_messages,
                failed_output=None,
                errors=last_errors,
                schema=schema,
            )
            continue

        total_latency_ms += generation.latency_ms
        last_raw = generation.raw_text
        validation = validate_json_response(
            generation.raw_text,
            schema=schema,
            allow_extraction=allow_extraction,
        )
        last_schema_name = validation.schema_name

        if validation.is_valid:
            return StructuredGenerationResult(
                success=True,
                output=validation.data,
                errors=[],
                retry_count=attempt_idx,
                latency_ms=round(total_latency_ms, 2),
                attempts=attempt_idx + 1,
                schema_name=validation.schema_name,
                raw_output=generation.raw_text,
            )

        last_errors = validation.errors
        if attempt_idx >= max_retries:
            return StructuredGenerationResult(
                success=False,
                output=None,
                errors=last_errors,
                retry_count=attempt_idx,
                latency_ms=round(total_latency_ms, 2),
                attempts=attempt_idx + 1,
                schema_name=last_schema_name,
                raw_output=last_raw,
                error_type="validation_error",
            )

        current_messages = build_retry_messages(
            base_messages=base_messages,
            failed_output=generation.raw_text,
            errors=last_errors,
            schema=schema,
        )

    return StructuredGenerationResult(
        success=False,
        output=None,
        errors=last_errors or ["Validation failed."],
        retry_count=max_retries,
        latency_ms=round(total_latency_ms, 2),
        attempts=max_retries + 1,
        schema_name=last_schema_name,
        raw_output=last_raw,
    )
