"""
serving/schemas.py
==================
Stage 4: Pydantic v2 structured output models and JSON Schema registry for Schema-Align SLM.

Covers every structured output family trained into `schema-align-sft:latest`:
1. Missing-info refusal (`{"error": "missing_info", "detail": ...}`)
2. Synthetic tool calls (`{"tool": ..., "parameters": {...}}` for all 8 TOOL_SCHEMAS)
3. Hugging Face Hermes tool calls (`{"name": ..., "arguments": {...}}`)
4. Synthetic JSON extraction schemas (all 7 extraction targets)
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, TypeAdapter, model_validator

StrictNonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class _StrictModel(BaseModel):
    """Base Pydantic v2 model enforcing strict types and forbidding extra fields."""

    model_config = ConfigDict(extra="forbid", strict=True)


# ---------------------------------------------------------------------------
# 1. Refusal schema
# ---------------------------------------------------------------------------


class RefusalResponse(_StrictModel):
    error: Literal["missing_info"]
    detail: StrictNonEmptyStr


# ---------------------------------------------------------------------------
# 2. Synthetic tool-call parameter & envelope schemas (8 tools)
# ---------------------------------------------------------------------------


class GetWeatherParams(_StrictModel):
    location: StrictNonEmptyStr
    unit: Literal["celsius", "fahrenheit"] | None = None


class GetWeatherCall(_StrictModel):
    tool: Literal["get_weather"]
    parameters: GetWeatherParams


class BookFlightParams(_StrictModel):
    origin: StrictNonEmptyStr
    destination: StrictNonEmptyStr
    date: StrictNonEmptyStr
    seat_class: Literal["economy", "business", "first"] | None = None


class BookFlightCall(_StrictModel):
    tool: Literal["book_flight"]
    parameters: BookFlightParams


class SearchWebParams(_StrictModel):
    query: StrictNonEmptyStr
    num_results: int | None = Field(default=None, ge=1)


class SearchWebCall(_StrictModel):
    tool: Literal["search_web"]
    parameters: SearchWebParams


class SendEmailParams(_StrictModel):
    to: StrictNonEmptyStr
    subject: StrictNonEmptyStr
    body: StrictNonEmptyStr


class SendEmailCall(_StrictModel):
    tool: Literal["send_email"]
    parameters: SendEmailParams


class CreateCalendarEventParams(_StrictModel):
    title: StrictNonEmptyStr
    start_time: StrictNonEmptyStr
    end_time: StrictNonEmptyStr
    location: StrictNonEmptyStr | None = None

    @model_validator(mode="after")
    def _validate_time_order(self) -> "CreateCalendarEventParams":
        try:
            start_dt = datetime.fromisoformat(self.start_time)
            end_dt = datetime.fromisoformat(self.end_time)
            if end_dt <= start_dt:
                raise ValueError("end_time must be later than start_time.")
        except ValueError as exc:
            if "end_time must be later than start_time" in str(exc):
                raise
        return self


class CreateCalendarEventCall(_StrictModel):
    tool: Literal["create_calendar_event"]
    parameters: CreateCalendarEventParams


class GetStockPriceParams(_StrictModel):
    ticker: StrictNonEmptyStr
    currency: StrictNonEmptyStr | None = None


class GetStockPriceCall(_StrictModel):
    tool: Literal["get_stock_price"]
    parameters: GetStockPriceParams


class TranslateTextParams(_StrictModel):
    text: StrictNonEmptyStr
    source_language: StrictNonEmptyStr
    target_language: StrictNonEmptyStr


class TranslateTextCall(_StrictModel):
    tool: Literal["translate_text"]
    parameters: TranslateTextParams


class ExtractEntityParams(_StrictModel):
    text: StrictNonEmptyStr
    entity_type: Literal["person", "organization", "date", "location", "all"] | None = None


class ExtractEntityCall(_StrictModel):
    tool: Literal["extract_entity"]
    parameters: ExtractEntityParams


class CalculatorParams(_StrictModel):
    operation: Literal["add", "subtract", "multiply", "divide"]
    a: float
    b: float

    @model_validator(mode="after")
    def _validate_finite_and_divisor(self) -> "CalculatorParams":
        import math

        if not (math.isfinite(self.a) and math.isfinite(self.b)):
            raise ValueError("Calculator operands must be finite numbers.")
        if self.operation == "divide" and self.b == 0:
            raise ValueError("Division by zero is not allowed.")
        return self


class CalculatorCall(_StrictModel):
    tool: Literal["calculator"]
    parameters: CalculatorParams


class SearchDatabaseParams(_StrictModel):
    query: StrictNonEmptyStr
    limit: int = Field(default=5, ge=1, le=20)
    category: StrictNonEmptyStr | None = None


class SearchDatabaseCall(_StrictModel):
    tool: Literal["search_database"]
    parameters: SearchDatabaseParams


ToolCallOutput = Annotated[
    Union[
        GetWeatherCall,
        BookFlightCall,
        SearchWebCall,
        SendEmailCall,
        CreateCalendarEventCall,
        GetStockPriceCall,
        TranslateTextCall,
        ExtractEntityCall,
        CalculatorCall,
        SearchDatabaseCall,
    ],
    Field(discriminator="tool"),
]


# ---------------------------------------------------------------------------
# 3. HF Hermes function-calling envelope schema
# ---------------------------------------------------------------------------


class HermesFunctionCall(_StrictModel):
    name: StrictNonEmptyStr
    arguments: dict[str, Any]


# ---------------------------------------------------------------------------
# 4. Synthetic JSON extraction schemas (7 formats)
# ---------------------------------------------------------------------------


class UserInfoExtract(_StrictModel):
    name: StrictNonEmptyStr
    age: int = Field(ge=0)
    city: StrictNonEmptyStr


class OrderExtract(_StrictModel):
    order_id: StrictNonEmptyStr
    quantity: int = Field(ge=1)
    item: StrictNonEmptyStr


class ProductExtract(_StrictModel):
    name: StrictNonEmptyStr
    price: float = Field(ge=0.0)
    category: StrictNonEmptyStr


class LoginEventExtract(_StrictModel):
    user: StrictNonEmptyStr
    timestamp: StrictNonEmptyStr
    ip_address: StrictNonEmptyStr


class AppointmentExtract(_StrictModel):
    patient: StrictNonEmptyStr
    doctor: StrictNonEmptyStr
    date: StrictNonEmptyStr
    time: StrictNonEmptyStr


class InvoiceExtract(_StrictModel):
    vendor: StrictNonEmptyStr
    amount: float = Field(ge=0.0)
    due_date: StrictNonEmptyStr


class SensorReadingExtract(_StrictModel):
    device_id: StrictNonEmptyStr
    value: float
    unit: StrictNonEmptyStr
    timestamp: StrictNonEmptyStr


JsonExtractionOutput = Union[
    UserInfoExtract,
    OrderExtract,
    ProductExtract,
    LoginEventExtract,
    AppointmentExtract,
    InvoiceExtract,
    SensorReadingExtract,
]


# ---------------------------------------------------------------------------
# 5. Registry & Pydantic v2 JSON Schema generation
# ---------------------------------------------------------------------------

TOOL_CALL_MODELS: dict[str, type[_StrictModel]] = {
    "get_weather": GetWeatherCall,
    "book_flight": BookFlightCall,
    "search_web": SearchWebCall,
    "send_email": SendEmailCall,
    "create_calendar_event": CreateCalendarEventCall,
    "get_stock_price": GetStockPriceCall,
    "translate_text": TranslateTextCall,
    "extract_entity": ExtractEntityCall,
    "calculator": CalculatorCall,
    "search_database": SearchDatabaseCall,
}

JSON_EXTRACT_MODELS: dict[str, type[_StrictModel]] = {
    "user_info": UserInfoExtract,
    "order": OrderExtract,
    "product": ProductExtract,
    "login_event": LoginEventExtract,
    "appointment": AppointmentExtract,
    "invoice": InvoiceExtract,
    "sensor_reading": SensorReadingExtract,
}

SupportedOutput = Union[
    RefusalResponse,
    ToolCallOutput,
    HermesFunctionCall,
    JsonExtractionOutput,
]

SCHEMA_REGISTRY: dict[str, Any] = {
    "refusal": RefusalResponse,
    "hermes_function_call": HermesFunctionCall,
    "tool_call": ToolCallOutput,
    "json_extract": JsonExtractionOutput,
    "supported_output": SupportedOutput,
    **TOOL_CALL_MODELS,
    **JSON_EXTRACT_MODELS,
}


def resolve_schema_target(schema: str | type[BaseModel] | None) -> Any:
    """Resolve a schema name or Pydantic v2 BaseModel/TypeAdapter target."""
    if schema is None:
        return SupportedOutput
    if isinstance(schema, str):
        if schema not in SCHEMA_REGISTRY:
            known = ", ".join(sorted(SCHEMA_REGISTRY.keys()))
            raise ValueError(f"Unknown schema {schema!r}. Available schemas: {known}")
        return SCHEMA_REGISTRY[schema]
    if isinstance(schema, type) and issubclass(schema, BaseModel):
        return schema
    raise TypeError(f"schema must be a schema name, BaseModel subclass, or None; got {type(schema).__name__}")


def get_json_schema(schema: str | type[BaseModel] | None = None) -> dict[str, Any]:
    """Generate a JSON Schema dictionary using Pydantic v2 APIs."""
    target = resolve_schema_target(schema)
    if isinstance(target, type) and issubclass(target, BaseModel):
        return target.model_json_schema()
    return TypeAdapter(target).json_schema()
