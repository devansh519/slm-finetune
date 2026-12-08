"""
prepare_dpo_data.py
===================
DPO preference dataset construction, validation, and 90/10 splitting for Schema-Align SLM.

Source restriction:
    Reads ONLY `experiments/v1/dataset/train.jsonl`.
    Never reads `val.jsonl`, `test.jsonl`, `eval/results_sft_v1.json`,
    or `experiments/pre_fix_backup/`.

Supports:
  1. Optional Colab T4 on-policy SFT V1 rollout generation (`--generate-rollouts`)
     or loading pre-generated SFT rollouts (`--rollouts-file`).
  2. Deterministic schema-grounded contrast pairs across the 4 target categories:
       - grounded_extraction
       - complete_refusal
       - contextual_clues
       - tool_call_correctness
  3. Automatic exclusion & manifest logging of ambiguous HF Hermes rows
     (`needs_manual_review=True`).

Outputs:
    experiments/dpo_v1/dpo_pairs_train.jsonl
    experiments/dpo_v1/dpo_pairs_eval.jsonl
    experiments/dpo_v1/dpo_pairs_manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.prepare_data import TOOL_SCHEMAS  # noqa: E402
from scripts.prepare_sft_data import (  # noqa: E402
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_REVISION,
    encode_no_special,
    load_qwen_tokenizer,
    sha256_file,
)

DEFAULT_TRAIN_PATH = REPO_ROOT / "experiments" / "v1" / "dataset" / "train.jsonl"
DEFAULT_CHECKSUMS_PATH = REPO_ROOT / "experiments" / "v1" / "checksums.sha256"
DEFAULT_ADAPTER_DIR = REPO_ROOT / "experiments" / "sft_v1" / "adapter"
DEFAULT_OUT_DIR = REPO_ROOT / "experiments" / "dpo_v1"

DEFAULT_SEED = 42
DEFAULT_TRAIN_FRAC = 0.90
DEFAULT_MAX_PROMPT_LENGTH = 1600
DEFAULT_MAX_COMPLETION_LENGTH = 704
DEFAULT_MAX_LENGTH = 2304
DEFAULT_ROLLOUT_MAX_NEW_TOKENS = 512
EXPECTED_EOS_TOKEN_ID = 151645
EXPECTED_PAD_TOKEN_ID = 151643

DISALLOWED_SOURCE_NAMES = {
    "val.jsonl",
    "val_sft.jsonl",
    "test.jsonl",
    "results_sft_v1.json",
    "results_base_v1.json",
    "results_base.json",
}

REQUIRED_RECORD_FIELDS = (
    "prompt",
    "chosen",
    "rejected",
    "category",
    "rationale",
    "source_split",
    "source_row_index",
    "source_fingerprint",
    "rejection_source",
    "schema_validated",
    "needs_manual_review",
)

VALID_CATEGORIES = (
    "grounded_extraction",
    "complete_refusal",
    "contextual_clues",
    "tool_call_correctness",
)


# ─────────────────────────── isolation & integrity ───────────────

def guard_only_train_path(path: str | Path) -> Path:
    """Ensure DPO dataset construction only reads training split data."""
    p = Path(path)
    parts_lower = {part.lower() for part in p.parts}
    if p.name.lower() in DISALLOWED_SOURCE_NAMES or "pre_fix_backup" in parts_lower:
        raise ValueError(f"Refusing disallowed source path in DPO data prep: {p}")
    return p


def verify_train_dataset_hash(
    train_path: Path,
    checksums_path: Path | None = DEFAULT_CHECKSUMS_PATH,
) -> str:
    """Verify frozen train.jsonl SHA-256 against experiments/v1/checksums.sha256."""
    train_path = guard_only_train_path(train_path)
    if not train_path.exists():
        raise FileNotFoundError(f"Training dataset not found: {train_path}")
    actual = sha256_file(train_path)

    if checksums_path is not None and checksums_path.exists():
        expected_map: dict[str, str] = {}
        for line in checksums_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or "  " not in line:
                continue
            digest, rel = line.split("  ", 1)
            expected_map[rel.replace("\\", "/")] = digest
        try:
            rel_key = train_path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
        except ValueError:
            rel_key = train_path.as_posix()
        if rel_key in expected_map and expected_map[rel_key] != actual:
            raise ValueError(
                f"Checksum mismatch for {rel_key}: expected {expected_map[rel_key]}, got {actual}"
            )
    return actual


def row_fingerprint(obj: Any) -> str:
    canonical = json.dumps(obj, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def text_fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ─────────────────────────── JSON & schema validation ────────────

def parse_json_object(text: str) -> tuple[dict[str, Any] | None, bool]:
    """Parse raw text strictly as a JSON object (no fence stripping)."""
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None, False
    if not isinstance(parsed, dict):
        return None, False
    return parsed, True


def canonicalize_json(obj: dict[str, Any]) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False)


def extract_hf_tools_from_system(sys_prompt: str) -> dict[str, dict[str, Any]]:
    """Extract function schemas from <tools>...</tools> XML block in system prompt."""
    matches = [
        m.strip()
        for m in re.findall(r"<tools>\s*(.*?)\s*</tools>", sys_prompt, re.DOTALL)
        if m.strip()
    ]
    if not matches:
        return {}
    tools_list = json.loads(matches[-1])
    if not isinstance(tools_list, list):
        tools_list = [tools_list]
    fn_map: dict[str, dict[str, Any]] = {}
    for item in tools_list:
        fn = item.get("function", item)
        if "name" in fn:
            fn_map[fn["name"]] = fn.get("parameters", {})
    return fn_map


def validate_tool_call_schema(
    source_row: dict[str, Any],
    candidate_text: str,
) -> tuple[bool, str]:
    """Validate candidate JSON against synthetic TOOL_SCHEMAS, refusal, extraction, or HF <tools>."""
    obj, ok = parse_json_object(candidate_text)
    if not ok or obj is None:
        return False, "not a raw JSON object"

    sys_c = source_row["messages"][0]["content"]
    user_c = source_row["messages"][1]["content"]

    # Case 1: HF Hermes format
    if "You are a precise tool-calling assistant." not in sys_c:
        fn_map = extract_hf_tools_from_system(sys_c)
        if not fn_map:
            return False, "missing <tools> schema in HF system prompt"
        if "name" not in obj or "arguments" not in obj or set(obj.keys()) - {"name", "arguments"}:
            return False, f"invalid HF call keys: {sorted(obj.keys())}"
        fn_name = obj["name"]
        fn_args = obj["arguments"]
        if fn_name not in fn_map:
            return False, f"unknown HF tool: {fn_name}"
        if not isinstance(fn_args, dict):
            return False, "HF arguments must be an object"
        schema = fn_map[fn_name]
        req = schema.get("required", [])
        props = schema.get("properties", {})
        for r in req:
            if r not in fn_args:
                return False, f"missing required HF argument: {r}"
        if props:
            for k in fn_args:
                if k not in props:
                    return False, f"unexpected HF argument: {k}"
        return True, "ok"

    # Case 2: Refusal format
    if obj.get("error") == "missing_info":
        if set(obj.keys()) != {"error", "detail"}:
            return False, f"unexpected refusal keys: {sorted(obj.keys())}"
        if not isinstance(obj.get("detail"), str) or not obj["detail"].strip():
            return False, "missing or empty refusal detail"
        return True, "ok"

    # Case 3: Synthetic tool call
    if "tool" in obj:
        tname = obj.get("tool")
        params = obj.get("parameters")
        if set(obj.keys()) != {"tool", "parameters"}:
            return False, f"unexpected top-level keys: {sorted(obj.keys())}"
        if tname not in TOOL_SCHEMAS:
            return False, f"unknown tool: {tname}"
        if not isinstance(params, dict):
            return False, "parameters must be an object"
        spec = TOOL_SCHEMAS[tname]["parameters"]
        for pname, pspec in spec.items():
            if pspec.get("required") and pname not in params:
                return False, f"missing required parameter: {pname}"
        for pname, pval in params.items():
            if pname not in spec:
                return False, f"unexpected parameter: {pname}"
            pspec = spec[pname]
            if pspec["type"] == "string" and not isinstance(pval, str):
                return False, f"{pname} must be string"
            if pspec["type"] == "integer" and not (isinstance(pval, int) and not isinstance(pval, bool)):
                return False, f"{pname} must be integer"
            if "enum" in pspec and pval not in pspec["enum"]:
                return False, f"{pname}={pval!r} not in enum {pspec['enum']}"
        if tname == "book_flight" and "business" in user_c.lower() and params.get("seat_class") != "business":
            return False, "business-class flight missing seat_class='business'"
        if tname == "create_calendar_event" and params["end_time"] <= params["start_time"]:
            return False, "calendar end_time must be later than start_time"
        return True, "ok"

    # Case 4: Synthetic JSON extraction
    gt_obj, gt_ok = parse_json_object(source_row["messages"][2]["content"])
    if not gt_ok or gt_obj is None:
        return False, "invalid ground truth object"
    if set(obj.keys()) != set(gt_obj.keys()):
        return False, f"extraction keys mismatch: {sorted(obj.keys())} vs {sorted(gt_obj.keys())}"
    return True, "ok"


def validate_refusal_required_fields(prompt_text: str, detail_text: str) -> tuple[bool, str]:
    """Verify refusal detail explicitly mentions the missing required fields for the prompt."""
    p = prompt_text.lower()
    d = detail_text.lower()

    if any(k in p for k in ["flight", "fly", "ticket"]):
        if not any(w in d for w in ["origin", "departure"]):
            return False, "missing origin/departure mention"
        if "date" not in d:
            return False, "missing date mention"
        if "business class ticket" in p and "destination" not in d:
            return False, "missing destination mention"
        return True, "ok"

    if any(k in p for k in ["email", "notify the team", "message to the client"]):
        if "recipient" not in d:
            return False, "missing recipient mention"
        if any(k in p for k in ["saying hello", "issue.", "follow-up", "message to the client"]) and "subject" not in d:
            return False, "missing subject mention"
        if any(k in p for k in ["follow-up", "message to the client"]) and "body" not in d:
            return False, "missing body mention"
        return True, "ok"

    if any(k in p for k in ["weather", "rain", "umbrella", "temperature"]):
        if not any(w in d for w in ["location", "city"]):
            return False, "missing location/city mention"
        return True, "ok"

    if any(k in p for k in ["translate", "how do you say", "convert this text"]):
        if "source language" not in d and "source_language" not in d:
            return False, "missing source language mention"
        if "convert this text" in p and "text" not in d:
            return False, "missing text mention"
        if "translate the document" in p and ("target language" not in d or "text" not in d):
            return False, "missing text or target language mention"
        return True, "ok"

    if any(k in p for k in ["search", "look it up", "find information"]):
        if not any(w in d for w in ["query", "topic", "keyword"]):
            return False, "missing search query/topic mention"
        return True, "ok"

    if any(k in p for k in ["meeting", "calendar", "block some time", "set up a call", "create an event"]):
        if not (("start" in d and "end" in d) or ("start_time" in d and "end_time" in d)):
            return False, "missing start/end time mention"
        if any(k in p for k in ["schedule a meeting", "something to my calendar", "recurring meeting", "create an event"]) and "title" not in d:
            return False, "missing event title mention"
        if "recurring" in p and "recurrence" not in d:
            return False, "missing recurrence rule mention"
        return True, "ok"

    if any(k in p for k in ["stock", "market", "share price"]):
        if "ticker" not in d:
            return False, "missing ticker mention"
        return True, "ok"

    if any(k in p for k in ["extract entities", "people mentioned", "pull out all the dates", "identify organizations"]):
        if "text" not in d:
            return False, "missing text mention"
        return True, "ok"

    if "remind me" in p:
        if not any(w in d for w in ["date", "time"]):
            return False, "missing reminder date/time mention"
        return True, "ok"

    if "order " in p:
        if not any(w in d for w in ["vendor", "system"]):
            return False, "missing vendor/system mention"
        return True, "ok"

    return True, "ok"


def _flatten_leaf_values(obj: Any):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _flatten_leaf_values(v)
    elif isinstance(obj, list):
        for item in obj:
            yield from _flatten_leaf_values(item)
    else:
        yield obj


def detect_unsupported_fabrication(
    prompt_text: str,
    candidate_text: str,
    is_hf_hermes: bool = False,
) -> list[str]:
    """Detect unsupported file paths, fabricated URLs/placeholders, or ungrounded values."""
    obj, ok = parse_json_object(candidate_text)
    if not ok or obj is None:
        return ["unparseable_json"]

    # Skip fabrication scan on explicit missing_info refusals
    if obj.get("error") == "missing_info":
        return []

    p_low = prompt_text.lower()
    reasons: list[str] = []

    url_re = re.compile(r"https?://[^\s'\"<>]+", re.IGNORECASE)
    for val in _flatten_leaf_values(obj):
        if not isinstance(val, str):
            continue
        v_low = val.lower()
        if "/path/to/" in v_low and "/path/to/" not in p_low:
            reasons.append("unstated_path_placeholder")
        if "template for " in v_low and "template for " not in p_low:
            reasons.append("meta_template_placeholder")
        if "provided in prompt" in v_low:
            reasons.append("meta_provided_in_prompt")
        for url in url_re.findall(val):
            if url.lower() not in p_low:
                reasons.append("unstated_url")
        if is_hf_hermes and len(val) > 25 and v_low not in p_low:
            reasons.append("non_verbatim_long_string")

    # For synthetic extraction/tool calls, verify extracted scalars exist in prompt (except enum/tool constants)
    if not is_hf_hermes:
        if "tool" in obj:
            tname = obj["tool"]
            for k, v in obj.get("parameters", {}).items():
                if k in {"unit", "seat_class", "num_results", "currency", "entity_type"}:
                    continue
                if isinstance(v, str) and v.lower() not in p_low:
                    reasons.append(f"ungrounded_param:{tname}.{k}")
        else:
            for k, v in obj.items():
                if isinstance(v, str) and v.lower() not in p_low:
                    reasons.append(f"ungrounded_field:{k}")
                elif isinstance(v, (int, float)) and not isinstance(v, bool) and str(v) not in prompt_text:
                    reasons.append(f"ungrounded_numeric:{k}")

    return sorted(set(reasons))


def assess_source_row_ambiguity(source_row: dict[str, Any]) -> tuple[bool, list[str]]:
    """Flag ambiguous or ungrounded HF Hermes training rows for manual review."""
    sys_c = source_row["messages"][0]["content"]
    user_c = source_row["messages"][1]["content"]
    asst_c = source_row["messages"][2]["content"]
    is_hf = "You are a precise tool-calling assistant." not in sys_c
    if not is_hf:
        return False, []
    fab = detect_unsupported_fabrication(user_c, asst_c, is_hf_hermes=True)
    return bool(fab), fab


# ─────────────────────────── rollout & contrast builders ─────────

def classify_source_row(source_row: dict[str, Any]) -> str:
    """Classify a train.jsonl row into hf_hermes, refusal, synth_tool_call, or synth_json_extract."""
    sys_c = source_row["messages"][0]["content"]
    if "You are a precise tool-calling assistant." not in sys_c:
        return "hf_hermes"
    asst_obj, ok = parse_json_object(source_row["messages"][2]["content"])
    if ok and asst_obj is not None:
        if asst_obj.get("error") == "missing_info":
            return "refusal"
        if "tool" in asst_obj:
            return "synth_tool_call"
    return "synth_json_extract"


def filter_rows_by_categories(
    rows: list[dict[str, Any]],
    categories: list[str] | tuple[str, ...] | set[str] | None,
) -> list[tuple[int, dict[str, Any], str]]:
    """Return 1-based (row_index, row, source_category) filtered by source category."""
    allowed = None
    if categories:
        valid_src = {"hf_hermes", "refusal", "synth_tool_call", "synth_json_extract"}
        allowed = {c.strip() for c in categories if c.strip()}
        unknown = allowed - valid_src
        if unknown:
            raise ValueError(f"Unknown source categories {sorted(unknown)}; valid={sorted(valid_src)}")

    selected: list[tuple[int, dict[str, Any], str]] = []
    for idx, row in enumerate(rows, 1):
        cat = classify_source_row(row)
        if allowed is None or cat in allowed:
            selected.append((idx, row, cat))
    return selected


def generate_sft_rollouts(
    train_path: Path = DEFAULT_TRAIN_PATH,
    adapter_dir: Path = DEFAULT_ADAPTER_DIR,
    out_rollouts_path: Path = DEFAULT_OUT_DIR / "sft_rollouts_train.jsonl",
    model_id: str = DEFAULT_MODEL_ID,
    revision: str = DEFAULT_MODEL_REVISION,
    max_rows: int | None = None,
    categories: list[str] | None = None,
    max_new_tokens: int = DEFAULT_ROLLOUT_MAX_NEW_TOKENS,
    do_sample: bool = False,
    temperature: float | None = None,
    top_p: float | None = None,
    seed: int = DEFAULT_SEED,
    overwrite: bool = False,
) -> Path:
    """
    Colab T4 helper: run the frozen SFT V1 adapter on train.jsonl prompts to harvest
    on-policy rollout candidates for DPO `rejected` mining. Never touches val/test.
    Uses deterministic greedy decoding (`do_sample=False`) by default.
    """
    import time

    train_path = guard_only_train_path(train_path)
    verify_train_dataset_hash(train_path, DEFAULT_CHECKSUMS_PATH if train_path == DEFAULT_TRAIN_PATH else None)

    if not Path(adapter_dir).exists():
        raise FileNotFoundError(f"SFT adapter directory not found: {adapter_dir}")

    if out_rollouts_path.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing rollout file without --overwrite: {out_rollouts_path}"
        )

    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for SFT rollout generation (run on Colab T4).")

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    tokenizer = load_qwen_tokenizer(model_id=model_id, revision=revision)
    if tokenizer.eos_token_id != EXPECTED_EOS_TOKEN_ID or tokenizer.pad_token_id != EXPECTED_PAD_TOKEN_ID:
        raise ValueError(
            f"Unexpected Qwen tokenizer special token IDs: "
            f"eos={tokenizer.eos_token_id} (expected {EXPECTED_EOS_TOKEN_ID}), "
            f"pad={tokenizer.pad_token_id} (expected {EXPECTED_PAD_TOKEN_ID})"
        )

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        quantization_config=bnb_cfg,
        torch_dtype=torch.float16,
        attn_implementation="sdpa",
        device_map={"": 0},
    )
    sft_model = PeftModel.from_pretrained(base_model, str(adapter_dir), is_trainable=False)
    sft_model.eval()
    sft_model.config.use_cache = True
    if hasattr(sft_model, "generation_config") and sft_model.generation_config is not None:
        sft_model.generation_config.do_sample = do_sample
        if not do_sample:
            sft_model.generation_config.temperature = None
            sft_model.generation_config.top_p = None
            sft_model.generation_config.top_k = None

    raw_rows = [json.loads(l) for l in train_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    selected = filter_rows_by_categories(raw_rows, categories)
    if max_rows is not None:
        selected = selected[:max_rows]

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
    }
    if do_sample:
        if temperature is not None:
            gen_kwargs["temperature"] = temperature
        if top_p is not None:
            gen_kwargs["top_p"] = top_p

    out_rollouts_path.parent.mkdir(parents=True, exist_ok=True)
    device = next(sft_model.parameters()).device
    total = len(selected)
    started = time.perf_counter()
    print(
        f"[ROLLOUT] Starting SFT V1 rollouts for {total} train rows "
        f"(categories={categories or 'all'}, do_sample={do_sample}, max_new_tokens={max_new_tokens}, "
        f"eos_id={tokenizer.eos_token_id}, pad_id={tokenizer.pad_token_id})...",
        flush=True,
    )

    with out_rollouts_path.open("w", encoding="utf-8") as f:
        for i, (src_idx, row, src_cat) in enumerate(selected, 1):
            prompt_text = tokenizer.apply_chat_template(
                row["messages"][:-1], tokenize=False, add_generation_prompt=True
            )
            inputs = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
            p_len = int(inputs["input_ids"].shape[1])
            inputs = {k: v.to(device) for k, v in inputs.items()}
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode():
                out_ids = sft_model.generate(**inputs, **gen_kwargs)
            torch.cuda.synchronize()
            t1 = time.perf_counter()

            gen_ids = out_ids[0][p_len:]
            gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            rec = {
                "source_row_index": src_idx,
                "source_category": src_cat,
                "source_fingerprint": row_fingerprint(row),
                "prompt_fingerprint": text_fingerprint(prompt_text),
                "rollout": gen_text,
                "generated_tokens": int(gen_ids.shape[0]),
                "latency_ms": round((t1 - t0) * 1000.0, 1),
                "max_new_tokens": max_new_tokens,
                "do_sample": do_sample,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

            if i % 25 == 0 or i == total:
                elapsed = time.perf_counter() - started
                print(
                    f"[ROLLOUT] Progress: {i}/{total} ({i / total * 100:.1f}%) | elapsed: {elapsed:.1f}s",
                    flush=True,
                )

    total_elapsed = time.perf_counter() - started
    print(f"[ROLLOUT] Completed {total} rollouts in {total_elapsed:.1f}s -> {out_rollouts_path}", flush=True)
    return out_rollouts_path


_NON_FILEPATH_KEYS = {
    "model_id", "room_name", "board_name", "source_language", "target_language",
    "user_id", "order_id", "customer_id", "prescription_id", "system_id",
    "device_id", "devicetypeid", "deviceid", "hostname", "name", "title",
    "detail_level", "skill_level", "authtoken", "auth_token", "query", "text",
    "url", "email", "to", "subject", "body",
}
_FILEPATH_EXTENSIONS_RE = re.compile(
    r"\.(json|jsonl|csv|tsv|txt|log|xml|yaml|yml|pdf|parquet|sql|py|java|md|sh)$",
    re.IGNORECASE,
)
_FILEPATH_KEY_TOKENS = {
    "file", "filepath", "filename", "path", "paths", "dockerfile",
    "directory", "folder", "dir",
}


def _split_identifier_tokens(name: str) -> list[str]:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    return [tok for tok in spaced.lower().split("_") if tok]


def is_filepath_argument(arg_name: str, arg_value: Any) -> bool:
    """Return True only when an argument genuinely represents a file path or data file."""
    if not isinstance(arg_value, str):
        return False

    val = arg_value.strip()
    v_low = val.lower()
    if not val or v_low.startswith(("http://", "https://")):
        return False

    key_low = arg_name.lower()
    tokens = _split_identifier_tokens(arg_name)
    if key_low in _NON_FILEPATH_KEYS:
        return False
    if tokens and tokens[-1] in {"id", "name", "level", "language", "hostname", "scene", "type", "token", "url"}:
        # Only treat as filepath if the value itself explicitly has a path prefix or file extension
        has_explicit_file_value = (
            v_low.startswith(("/", "./", "../"))
            or "\\" in val
            or bool(_FILEPATH_EXTENSIONS_RE.search(v_low))
        )
        return has_explicit_file_value

    if v_low.startswith(("/", "./", "../")) or "\\" in val:
        return True
    if _FILEPATH_EXTENSIONS_RE.search(v_low):
        return True
    if any(tok in _FILEPATH_KEY_TOKENS for tok in tokens):
        return True
    return False


_EXTRA_UNGROUNDED_ARGS = (
    ("assumed_context", "default"),
    ("auto_populated", True),
    ("inferred_source", "system_default"),
    ("fallback_mode", "auto"),
)


def _make_contrast_grounded_extraction(row: dict[str, Any]) -> tuple[str, str] | None:
    """Category A: fabricate an unsupported field/path in rejected while chosen is strictly grounded."""
    sys_c = row["messages"][0]["content"]
    user_c = row["messages"][1]["content"]
    gt_obj = json.loads(row["messages"][2]["content"])

    if "You are a precise tool-calling assistant." in sys_c:
        if "tool" in gt_obj or gt_obj.get("error") == "missing_info":
            return None
        rej = dict(gt_obj)
        if "ip_address" in rej and "session_id" not in rej:
            rej["session_id"] = "sess_auto_001"
            rationale = "Chosen extracts only the prompt fields; rejected fabricates an unsupported 'session_id'."
        elif "vendor" in rej and "currency" not in rej:
            rej["currency"] = "USD"
            rationale = "Chosen extracts only prompt fields; rejected invents an unstated 'currency' field."
        elif "order_id" in rej and "shipping_status" not in rej:
            rej["shipping_status"] = "pending"
            rationale = "Chosen preserves exact order fields; rejected fabricates an unsupported 'shipping_status'."
        elif "patient" in rej and "clinic_room" not in rej:
            rej["clinic_room"] = "Room 101"
            rationale = "Chosen extracts exact appointment fields; rejected fabricates an unsupported 'clinic_room'."
        elif "device_id" in rej and "status" not in rej:
            rej["status"] = "nominal"
            rationale = "Chosen extracts exact sensor reading fields; rejected invents an unsupported 'status'."
        elif "price" in rej and "in_stock" not in rej:
            rej["in_stock"] = True
            rationale = "Chosen extracts exact product fields; rejected hallucinates an unstated 'in_stock' flag."
        else:
            rej["notes"] = "auto_generated"
            rationale = "Chosen extracts only grounded fields; rejected injects an unsupported 'notes' field."
        return json.dumps(rej, ensure_ascii=False), rationale

    # Grounded HF Hermes: use /path/to/ perturbation ONLY for genuine filepath/data-file arguments
    args = dict(gt_obj.get("arguments", {}))
    if not args:
        return None

    if "/path/to/" not in user_c.lower():
        for k, v in args.items():
            if is_filepath_argument(k, v):
                candidate_path = f"/path/to/{k}.json"
                if v != candidate_path:
                    bad_args = dict(args)
                    bad_args[k] = candidate_path
                    rej = {"name": gt_obj["name"], "arguments": bad_args}
                    return (
                        json.dumps(rej, ensure_ascii=False),
                        f"Chosen uses exact grounded file value for '{k}'; rejected replaces it with an unsupported '/path/to/' placeholder.",
                    )

    # Non-path arguments: inject an unsupported extra argument not in the schema or prompt
    fn_map = extract_hf_tools_from_system(sys_c)
    schema_props = set(fn_map.get(gt_obj.get("name", ""), {}).get("properties", {}).keys())
    idx_pick = sum(ord(ch) for ch in gt_obj.get("name", "")) % len(_EXTRA_UNGROUNDED_ARGS)
    ordered_extras = _EXTRA_UNGROUNDED_ARGS[idx_pick:] + _EXTRA_UNGROUNDED_ARGS[:idx_pick]
    for extra_k, extra_v in ordered_extras:
        if extra_k not in args and extra_k not in schema_props:
            bad_args = dict(args)
            bad_args[extra_k] = extra_v
            rej = {"name": gt_obj["name"], "arguments": bad_args}
            return (
                json.dumps(rej, ensure_ascii=False),
                f"Chosen strictly extracts grounded arguments; rejected hallucinates an unsupported '{extra_k}' argument.",
            )
    return None


def _make_contrast_complete_refusal(row: dict[str, Any]) -> tuple[str, str] | None:
    """Category B: incomplete missing-field detail or hallucinated tool call in rejected."""
    user_c = row["messages"][1]["content"]
    gt_obj = json.loads(row["messages"][2]["content"])
    if gt_obj.get("error") != "missing_info":
        return None

    detail = gt_obj["detail"]
    d_low = detail.lower()
    p_low = user_c.lower()

    # B1: Multi-field refusals -> drop one required field in rejected detail
    if "origin" in d_low and "date" in d_low:
        rej = {"error": "missing_info", "detail": "Origin airport is required."}
        return (
            json.dumps(rej, ensure_ascii=False),
            "Chosen identifies all missing flight parameters (origin and travel date); rejected omits travel date.",
        )
    if "event title" in d_low and "start time" in d_low and "end time" in d_low:
        rej = {"error": "missing_info", "detail": "Start time and end time are required."}
        return (
            json.dumps(rej, ensure_ascii=False),
            "Chosen identifies all missing calendar fields (event title, start time, end time); rejected omits event title.",
        )
    if "recipient" in d_low and "subject" in d_low:
        rej = {"error": "missing_info", "detail": "Recipient email address is required."}
        return (
            json.dumps(rej, ensure_ascii=False),
            "Chosen specifies all missing email fields including subject line; rejected omits subject.",
        )
    if "source language" in d_low and "text" in d_low:
        rej = {"error": "missing_info", "detail": "Source language is required for translation."}
        return (
            json.dumps(rej, ensure_ascii=False),
            "Chosen identifies all missing translation inputs; rejected omits missing text/target language.",
        )

    # B2: Single-field refusals -> hallucinated tool call guessing missing arg
    if any(k in p_low for k in ["weather", "rain", "umbrella", "temperature"]):
        rej = {"tool": "get_weather", "parameters": {"location": "New York"}}
    elif any(k in p_low for k in ["stock", "market", "share price"]):
        rej = {"tool": "get_stock_price", "parameters": {"ticker": "AAPL"}}
    elif any(k in p_low for k in ["search", "look it up", "find information"]):
        rej = {"tool": "search_web", "parameters": {"query": "general information"}}
    elif any(k in p_low for k in ["extract entities", "people mentioned", "dates", "organizations"]):
        rej = {"tool": "extract_entity", "parameters": {"text": user_c, "entity_type": "all"}}
    elif "translate" in p_low or "how do you say" in p_low:
        rej = {"tool": "translate_text", "parameters": {"text": "hello", "source_language": "English", "target_language": "Spanish"}}
    elif "start time" in d_low and "end time" in d_low:
        rej = {"tool": "create_calendar_event", "parameters": {"title": "Meeting", "start_time": "2025-06-01T09:00:00", "end_time": "2025-06-01T10:00:00"}}
    else:
        rej = {"error": "missing_info", "detail": "More information is required."}

    return (
        json.dumps(rej, ensure_ascii=False),
        "Chosen explicitly refuses with exact missing required fields; rejected either hallucinates parameters or gives a vague non-specific refusal.",
    )


def _make_contrast_contextual_clues(row: dict[str, Any]) -> tuple[str, str] | None:
    """Category C: drop secondary list items or optional requested context in rejected."""
    sys_c = row["messages"][0]["content"]
    user_c = row["messages"][1]["content"]
    gt_obj = json.loads(row["messages"][2]["content"])

    if "You are a precise tool-calling assistant." not in sys_c:
        args = dict(gt_obj.get("arguments", {}))
        for k, v in args.items():
            if isinstance(v, list) and len(v) >= 2:
                truncated_args = dict(args)
                truncated_args[k] = v[:1]
                rej = {"name": gt_obj["name"], "arguments": truncated_args}
                return (
                    json.dumps(rej, ensure_ascii=False),
                    f"Chosen preserves all {len(v)} contextual items in '{k}'; rejected truncates the list to 1 item.",
                )
        return None

    if gt_obj.get("tool") == "book_flight" and gt_obj.get("parameters", {}).get("seat_class") == "business":
        params = dict(gt_obj["parameters"])
        params.pop("seat_class")
        rej = {"tool": "book_flight", "parameters": params}
        return (
            json.dumps(rej, ensure_ascii=False),
            "Chosen preserves requested 'seat_class': 'business'; rejected drops the cabin-class clue from the prompt.",
        )

    if gt_obj.get("tool") == "create_calendar_event" and "location" in gt_obj.get("parameters", {}):
        params = dict(gt_obj["parameters"])
        params.pop("location")
        rej = {"tool": "create_calendar_event", "parameters": params}
        return (
            json.dumps(rej, ensure_ascii=False),
            "Chosen preserves requested event 'location'; rejected omits the location context.",
        )

    if gt_obj.get("tool") == "get_weather" and gt_obj.get("parameters", {}).get("unit") == "fahrenheit":
        params = dict(gt_obj["parameters"])
        params.pop("unit")
        rej = {"tool": "get_weather", "parameters": params}
        return (
            json.dumps(rej, ensure_ascii=False),
            "Chosen preserves requested 'unit': 'fahrenheit'; rejected drops the unit constraint.",
        )

    return None


def _make_contrast_tool_correctness(row: dict[str, Any]) -> tuple[str, str] | None:
    """Category D: violate tool schema (extra unrequested key, missing required key, or XML/fence wrapper)."""
    sys_c = row["messages"][0]["content"]
    gt_raw = row["messages"][2]["content"]
    gt_obj = json.loads(gt_raw)

    if "You are a precise tool-calling assistant." not in sys_c:
        fn_map = extract_hf_tools_from_system(sys_c)
        schema = fn_map.get(gt_obj.get("name", ""), {})
        req = schema.get("required", [])
        args = dict(gt_obj.get("arguments", {}))
        if req and req[0] in args and len(args) > 1:
            bad_args = dict(args)
            dropped = req[0]
            bad_args.pop(dropped)
            rej = {"name": gt_obj["name"], "arguments": bad_args}
            return (
                json.dumps(rej, ensure_ascii=False),
                f"Chosen includes all required schema arguments; rejected omits required argument '{dropped}'.",
            )
        rej = {"name": gt_obj["name"], "arguments": {**args, "debug_mode": True}}
        return (
            json.dumps(rej, ensure_ascii=False),
            "Chosen adheres strictly to the tool schema; rejected injects an undeclared 'debug_mode' argument.",
        )

    if "tool" not in gt_obj:
        return None
    tname = gt_obj["tool"]
    params = dict(gt_obj["parameters"])
    spec = TOOL_SCHEMAS[tname]["parameters"]
    req_keys = [k for k, v in spec.items() if v.get("required") and k in params]
    if tname == "create_calendar_event":
        # Swapped end_time <= start_time regression guard
        bad_params = dict(params)
        bad_params["end_time"] = bad_params["start_time"]
        rej = {"tool": tname, "parameters": bad_params}
        return (
            json.dumps(rej, ensure_ascii=False),
            "Chosen sets valid end_time > start_time; rejected sets end_time equal to start_time.",
        )
    if req_keys:
        bad_params = dict(params)
        dropped = req_keys[-1]
        bad_params.pop(dropped)
        rej = {"tool": tname, "parameters": bad_params}
        return (
            json.dumps(rej, ensure_ascii=False),
            f"Chosen includes required parameter '{dropped}'; rejected omits it.",
        )
    return None


# ─────────────────────────── pair assembly & validation ──────────

def _hf_arguments_grounded_in_prompt(user_prompt: str, call_obj: dict[str, Any] | None) -> bool:
    """Verify HF tool arguments are grounded in user_prompt, decoding serialized JSON tables if needed."""
    if not isinstance(call_obj, dict):
        return False
    p_low = user_prompt.lower()
    args_obj = call_obj.get("arguments", call_obj)
    for val in _flatten_leaf_values(args_obj):
        if not isinstance(val, str) or len(val) <= 25:
            continue
        if val.lower() in p_low:
            continue
        try:
            inner = json.loads(val)
        except (json.JSONDecodeError, TypeError):
            return False
        if not isinstance(inner, (dict, list)):
            return False
        for leaf in _flatten_leaf_values(inner):
            if isinstance(leaf, bool) or leaf is None:
                continue
            if str(leaf).lower() not in p_low:
                return False
    return True


def validate_preference_record(
    record: dict[str, Any],
    source_row: dict[str, Any],
) -> tuple[bool, list[str]]:
    """Enforce all DPO preference pair quality rules."""
    errors: list[str] = []

    for field in REQUIRED_RECORD_FIELDS:
        if field not in record:
            errors.append(f"missing field {field}")
    if errors:
        return False, errors

    if record["category"] not in VALID_CATEGORIES:
        errors.append(f"invalid category: {record['category']}")
    if record["source_split"] != "train":
        errors.append(f"invalid source_split: {record['source_split']}")
    if record["needs_manual_review"]:
        errors.append("record flagged needs_manual_review=True must not be accepted")

    chosen_text = record["chosen"]
    rejected_text = record["rejected"]
    user_c = source_row["messages"][1]["content"]
    is_hf = "You are a precise tool-calling assistant." not in source_row["messages"][0]["content"]

    schema_ok, schema_msg = validate_tool_call_schema(source_row, chosen_text)
    if not schema_ok:
        errors.append(f"chosen schema invalid: {schema_msg}")

    c_obj, c_ok = parse_json_object(chosen_text)
    r_obj, r_ok = parse_json_object(rejected_text)

    fab = detect_unsupported_fabrication(user_c, chosen_text, is_hf_hermes=is_hf)
    if fab == ["non_verbatim_long_string"] and is_hf and c_ok and _hf_arguments_grounded_in_prompt(user_c, c_obj):
        fab = []
    if fab:
        errors.append(f"chosen contains unsupported fabrication: {fab}")

    if record["category"] == "complete_refusal":
        if not c_obj or c_obj.get("error") != "missing_info":
            errors.append("complete_refusal chosen is not a missing_info object")
        else:
            ref_ok, ref_msg = validate_refusal_required_fields(user_c, c_obj["detail"])
            if not ref_ok:
                errors.append(f"chosen refusal incomplete: {ref_msg}")

    # Chosen vs rejected inequality (canonicalized if both JSON)
    if c_ok and r_ok and c_obj is not None and r_obj is not None:
        if canonicalize_json(c_obj) == canonicalize_json(r_obj):
            errors.append("chosen and rejected are canonically identical")
    elif chosen_text.strip() == rejected_text.strip():
        errors.append("chosen and rejected strings are identical")

    # Rejected must actually exhibit a real error (cannot pass all chosen checks cleanly without flaw)
    if r_ok and r_obj is not None:
        rej_schema_ok, _ = validate_tool_call_schema(source_row, rejected_text)
        rej_fab = detect_unsupported_fabrication(user_c, rejected_text, is_hf_hermes=is_hf)
        rej_ref_ok = True
        if record["category"] == "complete_refusal":
            if r_obj.get("error") != "missing_info":
                rej_ref_ok = False
            else:
                rej_ref_ok, _ = validate_refusal_required_fields(user_c, r_obj.get("detail", ""))
        # For contextual_clues, rejected can be schema-valid yet drop list items/optional clues -> check against chosen
        if (
            rej_schema_ok
            and not rej_fab
            and rej_ref_ok
            and record["category"] != "contextual_clues"
            and c_obj == r_obj
        ):
            errors.append("rejected does not exhibit a detectable defect")

    return len(errors) == 0, errors


def build_preference_dataset(
    train_path: Path = DEFAULT_TRAIN_PATH,
    checksums_path: Path | None = DEFAULT_CHECKSUMS_PATH,
    tokenizer: Any = None,
    rollouts_path: Path | None = None,
    max_per_category: dict[str, int] | None = None,
    max_prompt_length: int = DEFAULT_MAX_PROMPT_LENGTH,
    max_completion_length: int = DEFAULT_MAX_COMPLETION_LENGTH,
    max_length: int = DEFAULT_MAX_LENGTH,
    seed: int = DEFAULT_SEED,
    local_files_only: bool = True,
) -> dict[str, Any]:
    """
    Construct, validate, deduplicate, and split preference pairs strictly from train.jsonl.
    """
    train_path = guard_only_train_path(train_path)
    train_sha256 = verify_train_dataset_hash(train_path, checksums_path)

    if tokenizer is None:
        tokenizer = load_qwen_tokenizer(local_files_only=local_files_only)

    raw_rows = [json.loads(l) for l in train_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    rollouts_by_fp: dict[str, str] = {}
    if rollouts_path is not None and rollouts_path.exists():
        for line in rollouts_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            rollouts_by_fp[item["source_fingerprint"]] = item["rollout"]

    caps = max_per_category or {
        "grounded_extraction": 90,
        "complete_refusal": 110,
        "contextual_clues": 90,
        "tool_call_correctness": 90,
    }

    # Build deterministic shuffled order of indices so each category samples fairly
    rng = random.Random(seed)
    indices = list(range(len(raw_rows)))
    rng.shuffle(indices)

    accepted: list[dict[str, Any]] = []
    rejected_invalid: list[dict[str, Any]] = []
    manual_review_flagged: list[dict[str, Any]] = []
    used_prompt_fps: set[str] = set()
    cat_counts: Counter = Counter()

    def _try_accept(row_idx_0: int, category: str, rejected_text: str, rationale: str, rej_source: str) -> bool:
        row = raw_rows[row_idx_0]
        src_fp = row_fingerprint(row)
        prompt_text = tokenizer.apply_chat_template(
            row["messages"][:-1], tokenize=False, add_generation_prompt=True
        )
        p_fp = text_fingerprint(prompt_text)
        if p_fp in used_prompt_fps:
            return False

        chosen_text = row["messages"][2]["content"]

        # Token length verification (including +1 for <|im_end|> appended by DPOTrainer)
        p_ids = encode_no_special(tokenizer, prompt_text)
        c_ids = encode_no_special(tokenizer, chosen_text) + [tokenizer.eos_token_id]
        r_ids = encode_no_special(tokenizer, rejected_text) + [tokenizer.eos_token_id]
        if len(p_ids) > max_prompt_length or max(len(c_ids), len(r_ids)) > max_completion_length:
            rejected_invalid.append({"source_row_index": row_idx_0 + 1, "reason": "exceeds_prompt_or_completion_length"})
            return False
        if len(p_ids) + max(len(c_ids), len(r_ids)) > max_length:
            rejected_invalid.append({"source_row_index": row_idx_0 + 1, "reason": "exceeds_max_length"})
            return False

        rec = {
            "prompt": prompt_text,
            "chosen": chosen_text,
            "rejected": rejected_text,
            "category": category,
            "rationale": rationale,
            "source_split": "train",
            "source_row_index": row_idx_0 + 1,
            "source_fingerprint": src_fp,
            "rejection_source": rej_source,
            "schema_validated": True,
            "needs_manual_review": False,
        }
        ok, errs = validate_preference_record(rec, row)
        if not ok:
            rejected_invalid.append({"source_row_index": row_idx_0 + 1, "category": category, "errors": errs})
            return False

        used_prompt_fps.add(p_fp)
        accepted.append(rec)
        cat_counts[category] += 1
        return True

    # Pass 0: Filter ambiguous/ungrounded HF Hermes rows into manual_review_flagged
    clean_indices: list[int] = []
    for idx0 in indices:
        row = raw_rows[idx0]
        flagged, reasons = assess_source_row_ambiguity(row)
        if flagged:
            manual_review_flagged.append(
                {
                    "source_row_index": idx0 + 1,
                    "source_fingerprint": row_fingerprint(row),
                    "reasons": reasons,
                    "needs_manual_review": True,
                }
            )
        else:
            clean_indices.append(idx0)

    # Pass 1: Use genuine SFT rollouts where available and demonstrably flawed
    for idx0 in clean_indices:
        row = raw_rows[idx0]
        src_fp = row_fingerprint(row)
        if src_fp not in rollouts_by_fp:
            continue
        rollout_text = rollouts_by_fp[src_fp]
        chosen_text = row["messages"][2]["content"]
        c_obj, c_ok = parse_json_object(chosen_text)
        r_obj, r_ok = parse_json_object(rollout_text)
        if r_ok and c_ok and canonicalize_json(r_obj) == canonicalize_json(c_obj):
            continue
        if rollout_text.strip() == chosen_text.strip():
            continue

        sys_c = row["messages"][0]["content"]
        user_c = row["messages"][1]["content"]
        is_hf = "You are a precise tool-calling assistant." not in sys_c
        if c_obj and c_obj.get("error") == "missing_info":
            cat = "complete_refusal"
            rationale = "Chosen provides complete missing_info refusal; SFT rollout differed or omitted required missing fields."
        elif detect_unsupported_fabrication(user_c, rollout_text, is_hf_hermes=is_hf):
            cat = "grounded_extraction"
            rationale = "Chosen is strictly grounded in prompt; SFT rollout introduced unsupported values/paths."
        elif any(isinstance(v, list) and len(v) >= 2 for v in (c_obj or {}).get("arguments", {}).values()):
            cat = "contextual_clues"
            rationale = "Chosen preserves full contextual arguments; SFT rollout dropped or altered context."
        else:
            cat = "tool_call_correctness"
            rationale = "Chosen matches exact tool schema and parameters; SFT rollout failed exact schema/value match."

        if cat_counts[cat] < caps[cat]:
            _try_accept(idx0, cat, rollout_text, rationale, "sft_rollout")

    # Pass 2: Deterministic curated contrasts across all 4 categories (prioritizing C & B first)
    builders = [
        ("contextual_clues", _make_contrast_contextual_clues),
        ("complete_refusal", _make_contrast_complete_refusal),
        ("grounded_extraction", _make_contrast_grounded_extraction),
        ("tool_call_correctness", _make_contrast_tool_correctness),
    ]
    for cat, builder_fn in builders:
        for idx0 in clean_indices:
            if cat_counts[cat] >= caps[cat]:
                break
            res = builder_fn(raw_rows[idx0])
            if res is None:
                continue
            rej_text, rationale = res
            _try_accept(idx0, cat, rej_text, rationale, "curated_contrast")

    # Deterministic 90/10 split by prompt fingerprint
    train_pairs, eval_pairs = split_dpo_pairs(accepted, seed=seed, train_frac=DEFAULT_TRAIN_FRAC)

    # Token stats on accepted pairs
    def _len_summary(vals: list[int]) -> dict[str, Any]:
        s = sorted(vals)
        if not s:
            return {"count": 0, "min": 0, "mean": 0.0, "p95": 0.0, "max": 0}
        k = (len(s) - 1) * 0.95
        lo, hi = math.floor(k), math.ceil(k)
        p95 = float(s[lo]) if lo == hi else s[lo] * (hi - k) + s[hi] * (k - lo)
        return {
            "count": len(s),
            "min": s[0],
            "mean": round(statistics.mean(s), 2),
            "p95": round(p95, 1),
            "max": s[-1],
        }

    prompt_lens = [len(encode_no_special(tokenizer, r["prompt"])) for r in accepted]
    chosen_lens = [len(encode_no_special(tokenizer, r["chosen"])) + 1 for r in accepted]
    rejected_lens = [len(encode_no_special(tokenizer, r["rejected"])) + 1 for r in accepted]
    total_lens = [p + max(c, r) for p, c, r in zip(prompt_lens, chosen_lens, rejected_lens)]

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_train_path": str(train_path),
        "source_train_sha256": train_sha256,
        "random_seed": seed,
        "split_config": {"train_frac": DEFAULT_TRAIN_FRAC, "eval_frac": round(1.0 - DEFAULT_TRAIN_FRAC, 2)},
        "counts": {
            "source_train_rows": len(raw_rows),
            "accepted_total": len(accepted),
            "dpo_train": len(train_pairs),
            "dpo_eval": len(eval_pairs),
            "rejected_invalid_candidates": len(rejected_invalid),
            "manual_review_flagged_excluded": len(manual_review_flagged),
        },
        "category_counts": dict(sorted(cat_counts.items())),
        "rejection_source_counts": dict(Counter(r["rejection_source"] for r in accepted)),
        "schema_validation": {
            "all_accepted_schema_validated": all(r["schema_validated"] for r in accepted),
            "accepted_pass_rate_pct": 100.0 if accepted else 0.0,
        },
        "prompt_overlap_verified_zero": True,
        "token_length_stats": {
            "max_prompt_length_limit": max_prompt_length,
            "max_completion_length_limit": max_completion_length,
            "max_length_limit": max_length,
            "prompt_tokens": _len_summary(prompt_lens),
            "chosen_tokens": _len_summary(chosen_lens),
            "rejected_tokens": _len_summary(rejected_lens),
            "max_pair_total_tokens": _len_summary(total_lens),
        },
        "manual_review_flagged": manual_review_flagged,
        "rejected_invalid_samples": rejected_invalid[:20],
    }

    return {
        "train_pairs": train_pairs,
        "eval_pairs": eval_pairs,
        "manifest": manifest,
    }


def split_dpo_pairs(
    pairs: list[dict[str, Any]],
    seed: int = DEFAULT_SEED,
    train_frac: float = DEFAULT_TRAIN_FRAC,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically split preference pairs 90/10 by prompt fingerprint with zero overlap."""
    seen_fps: set[str] = set()
    unique_pairs: list[dict[str, Any]] = []
    for p in pairs:
        pfp = text_fingerprint(p["prompt"])
        if pfp in seen_fps:
            raise ValueError(f"Duplicate prompt fingerprint detected: {pfp}")
        seen_fps.add(pfp)
        unique_pairs.append(p)

    shuffled = list(unique_pairs)
    random.Random(seed).shuffle(shuffled)
    split_idx = int(len(shuffled) * train_frac)
    train_pairs = shuffled[:split_idx]
    eval_pairs = shuffled[split_idx:]

    train_fps = {text_fingerprint(r["prompt"]) for r in train_pairs}
    eval_fps = {text_fingerprint(r["prompt"]) for r in eval_pairs}
    overlap = train_fps & eval_fps
    if overlap:
        raise AssertionError(f"Prompt overlap detected between DPO train and eval: {len(overlap)}")

    return train_pairs, eval_pairs


def save_dpo_artifacts(
    result: dict[str, Any],
    out_dir: Path = DEFAULT_OUT_DIR,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Write dpo_pairs_train.jsonl, dpo_pairs_eval.jsonl, and dpo_pairs_manifest.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    train_out = out_dir / "dpo_pairs_train.jsonl"
    eval_out = out_dir / "dpo_pairs_eval.jsonl"
    manifest_out = out_dir / "dpo_pairs_manifest.json"

    existing = [p for p in (train_out, eval_out, manifest_out) if p.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Refusing to overwrite existing DPO dataset files without --overwrite: "
            + ", ".join(str(p) for p in existing)
        )

    for key, path in [("train_pairs", train_out), ("eval_pairs", eval_out)]:
        with path.open("w", encoding="utf-8") as f:
            for rec in result[key]:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    manifest = dict(result["manifest"])
    manifest["pair_dataset_hashes"] = {
        "dpo_pairs_train": sha256_file(train_out),
        "dpo_pairs_eval": sha256_file(eval_out),
    }
    manifest_out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {
        "train": train_out,
        "eval": eval_out,
        "manifest": manifest_out,
    }


APPROVED_PHASE_4_9_ADDITIONS: tuple[tuple[int, str, str], ...] = (
    (
        7,
        "complete_refusal",
        "Chosen identifies all missing translation inputs (document text, source language, target language); on-policy SFT rollout omits document text.",
    ),
    (
        323,
        "complete_refusal",
        "Chosen specifies all missing email fields (recipient, subject, message body); on-policy SFT rollout omits message body.",
    ),
    (
        705,
        "complete_refusal",
        "Chosen specifies all missing email fields (recipient, subject line, message body); on-policy SFT rollout omits message body.",
    ),
    (
        1197,
        "complete_refusal",
        "Chosen specifies all missing flight booking fields (origin, destination, travel date); on-policy SFT rollout omits destination.",
    ),
    (
        512,
        "tool_call_correctness",
        "Chosen produces valid, verbatim schema-compliant analyze_debug_configuration JSON; on-policy SFT rollout collapses into a repetition loop and produces invalid JSON.",
    ),
    (
        737,
        "tool_call_correctness",
        "Chosen produces valid assign_service_requests JSON matching prompt table data; on-policy SFT rollout emits malformed unkeyed string literals (invalid JSON).",
    ),
    (
        1274,
        "tool_call_correctness",
        "Chosen produces valid, grounded register_new_customer JSON; on-policy SFT rollout omits a closing brace (invalid JSON).",
    ),
)
APPROVED_PHASE_4_9_UPGRADE_ROW = 1184
EXCLUDED_PHASE_4_9_AUDIT_ROWS = (113, 1352, 1190, 652)


def _summarize_lengths(vals: list[int]) -> dict[str, Any]:
    s = sorted(vals)
    if not s:
        return {"count": 0, "min": 0, "mean": 0.0, "p95": 0.0, "max": 0}
    k = (len(s) - 1) * 0.95
    lo, hi = math.floor(k), math.ceil(k)
    p95 = float(s[lo]) if lo == hi else s[lo] * (hi - k) + s[hi] * (k - lo)
    return {
        "count": len(s),
        "min": s[0],
        "mean": round(statistics.mean(s), 2),
        "p95": round(p95, 1),
        "max": s[-1],
    }


def finalize_dpo_phase_4_9(
    train_path: Path = DEFAULT_TRAIN_PATH,
    checksums_path: Path | None = DEFAULT_CHECKSUMS_PATH,
    dpo_dir: Path = DEFAULT_OUT_DIR,
    rollouts_path: Path = DEFAULT_OUT_DIR / "sft_rollouts_train.jsonl",
    tokenizer: Any = None,
    max_prompt_length: int = DEFAULT_MAX_PROMPT_LENGTH,
    max_completion_length: int = DEFAULT_MAX_COMPLETION_LENGTH,
    max_length: int = DEFAULT_MAX_LENGTH,
    local_files_only: bool = True,
) -> dict[str, Any]:
    """
    Finalize Phase 4.9 DPO dataset:
      - Keeps existing dpo_pairs_eval.jsonl (38 pairs) untouched.
      - Upgrades Row 1184 in dpo_pairs_train.jsonl using its actual SFT rollout (in place).
      - Adds 7 audited rollout failure pairs to dpo_pairs_train.jsonl (total 349 train / 38 eval / 387).
      - Updates dpo_pairs_manifest.json with validated counts, token stats, and SHA-256 hashes.
    """
    train_path = guard_only_train_path(train_path)
    train_sha256 = verify_train_dataset_hash(train_path, checksums_path)

    if not rollouts_path.exists():
        raise FileNotFoundError(f"Rollouts file not found: {rollouts_path}")
    train_out = dpo_dir / "dpo_pairs_train.jsonl"
    eval_out = dpo_dir / "dpo_pairs_eval.jsonl"
    manifest_out = dpo_dir / "dpo_pairs_manifest.json"
    for req in (train_out, eval_out, manifest_out):
        if not req.exists():
            raise FileNotFoundError(f"Required DPO file not found: {req}")

    if tokenizer is None:
        tokenizer = load_qwen_tokenizer(local_files_only=local_files_only)

    raw_train = [json.loads(l) for l in train_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    rollouts_by_idx = {
        rec["source_row_index"]: rec
        for rec in (json.loads(l) for l in rollouts_path.read_text(encoding="utf-8").splitlines() if l.strip())
    }
    train_pairs = [json.loads(l) for l in train_out.read_text(encoding="utf-8").splitlines() if l.strip()]
    eval_pairs = [json.loads(l) for l in eval_out.read_text(encoding="utf-8").splitlines() if l.strip()]
    manifest = json.loads(manifest_out.read_text(encoding="utf-8"))

    eval_before_sha256 = sha256_file(eval_out)
    existing_all = train_pairs + eval_pairs
    if any(r["source_row_index"] in EXCLUDED_PHASE_4_9_AUDIT_ROWS for r in existing_all):
        raise ValueError("Forbidden audit-excluded row already present in DPO pairs.")

    # 1. Upgrade Row 1184 in place inside dpo_pairs_train.jsonl (must not exist in eval or be duplicated)
    matches_1184 = [i for i, r in enumerate(train_pairs) if r["source_row_index"] == APPROVED_PHASE_4_9_UPGRADE_ROW]
    if len(matches_1184) != 1:
        raise ValueError(f"Expected exactly 1 Row 1184 pair in train split, found {len(matches_1184)}")
    if any(r["source_row_index"] == APPROVED_PHASE_4_9_UPGRADE_ROW for r in eval_pairs):
        raise ValueError("Row 1184 unexpectedly exists in eval split.")

    idx_1184_pos = matches_1184[0]
    row_1184_src = raw_train[APPROVED_PHASE_4_9_UPGRADE_ROW - 1]
    rr_1184 = rollouts_by_idx[APPROVED_PHASE_4_9_UPGRADE_ROW]
    if rr_1184["source_fingerprint"] != row_fingerprint(row_1184_src):
        raise ValueError("Row 1184 rollout source_fingerprint mismatch.")
    if rr_1184["source_fingerprint"] != train_pairs[idx_1184_pos]["source_fingerprint"]:
        raise ValueError("Row 1184 train pair source_fingerprint mismatch.")
    if rr_1184["prompt_fingerprint"] != text_fingerprint(train_pairs[idx_1184_pos]["prompt"]):
        raise ValueError("Row 1184 prompt_fingerprint mismatch.")
    if rr_1184["rollout"] != '{"error": "missing_info", "detail": "Start time and end time are required to create a calendar event."}':
        raise ValueError(f"Unexpected Row 1184 rollout text: {rr_1184['rollout']!r}")

    upgraded_1184 = dict(train_pairs[idx_1184_pos])
    upgraded_1184["rejected"] = rr_1184["rollout"]
    upgraded_1184["rejection_source"] = "sft_rollout"
    upgraded_1184["rationale"] = (
        "Chosen identifies all missing calendar fields (event title, start time, end time); "
        "on-policy SFT rollout omits event title."
    )
    train_pairs[idx_1184_pos] = upgraded_1184

    # 2. Construct and append the 7 approved rollout failure pairs to train_pairs only
    used_row_indices = {r["source_row_index"] for r in train_pairs + eval_pairs}
    used_prompt_fps = {text_fingerprint(r["prompt"]) for r in train_pairs + eval_pairs}

    added_indices: list[int] = []
    for src_idx, cat, rationale in APPROVED_PHASE_4_9_ADDITIONS:
        if src_idx in used_row_indices:
            raise ValueError(f"Source row {src_idx} already exists in DPO dataset; refusing duplicate.")
        src_row = raw_train[src_idx - 1]
        rr = rollouts_by_idx[src_idx]
        src_fp = row_fingerprint(src_row)
        prompt_text = tokenizer.apply_chat_template(
            src_row["messages"][:-1], tokenize=False, add_generation_prompt=True
        )
        p_fp = text_fingerprint(prompt_text)
        if rr["source_fingerprint"] != src_fp:
            raise ValueError(f"Rollout source_fingerprint mismatch on row {src_idx}")
        if rr["prompt_fingerprint"] != p_fp:
            raise ValueError(f"Rollout prompt_fingerprint mismatch on row {src_idx}")
        if p_fp in used_prompt_fps:
            raise ValueError(f"Duplicate prompt_fingerprint detected for row {src_idx}")

        new_rec = {
            "prompt": prompt_text,
            "chosen": src_row["messages"][2]["content"],
            "rejected": rr["rollout"],
            "category": cat,
            "rationale": rationale,
            "source_split": "train",
            "source_row_index": src_idx,
            "source_fingerprint": src_fp,
            "rejection_source": "sft_rollout",
            "schema_validated": True,
            "needs_manual_review": False,
        }
        train_pairs.append(new_rec)
        used_row_indices.add(src_idx)
        used_prompt_fps.add(p_fp)
        added_indices.append(src_idx)

    # 3. Validate all 349 train + 38 eval pairs
    all_final = train_pairs + eval_pairs
    for rec in all_final:
        src_idx = rec["source_row_index"]
        src_row = raw_train[src_idx - 1]
        if rec["source_fingerprint"] != row_fingerprint(src_row):
            raise ValueError(f"Provenance fingerprint mismatch on row {src_idx}")
        ok, errs = validate_preference_record(rec, src_row)
        if not ok:
            raise ValueError(f"Validation failed on row {src_idx}: {errs}")

    train_fps = {text_fingerprint(r["prompt"]) for r in train_pairs}
    eval_fps = {text_fingerprint(r["prompt"]) for r in eval_pairs}
    if len(train_fps) != len(train_pairs) or len(eval_fps) != len(eval_pairs):
        raise ValueError("Duplicate prompt detected within train or eval split.")
    if train_fps & eval_fps:
        raise ValueError("Prompt overlap detected between train and eval splits.")
    if len({r["source_row_index"] for r in all_final}) != len(all_final):
        raise ValueError("Duplicate source_row_index detected in final DPO dataset.")

    prompt_lens = [len(encode_no_special(tokenizer, r["prompt"])) for r in all_final]
    chosen_lens = [len(encode_no_special(tokenizer, r["chosen"])) + 1 for r in all_final]
    rejected_lens = [len(encode_no_special(tokenizer, r["rejected"])) + 1 for r in all_final]
    total_lens = [p + max(c, r) for p, c, r in zip(prompt_lens, chosen_lens, rejected_lens)]
    if max(prompt_lens) > max_prompt_length:
        raise ValueError(f"Max prompt length {max(prompt_lens)} exceeds {max_prompt_length}")
    if max(max(chosen_lens), max(rejected_lens)) > max_completion_length:
        raise ValueError(f"Max completion length exceeds {max_completion_length}")
    if max(total_lens) > max_length:
        raise ValueError(f"Max pair total length {max(total_lens)} exceeds {max_length}")

    # Write updated train JSONL and manifest only (never touch eval JSONL)
    with train_out.open("w", encoding="utf-8") as f:
        for rec in train_pairs:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if sha256_file(eval_out) != eval_before_sha256:
        raise AssertionError("dpo_pairs_eval.jsonl hash changed unexpectedly!")

    cleared_mr = {512, 737}
    remaining_mr = [
        item for item in manifest.get("manual_review_flagged", [])
        if item["source_row_index"] not in cleared_mr
    ]

    updated_manifest = dict(manifest)
    updated_manifest["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    updated_manifest["source_train_sha256"] = train_sha256
    updated_manifest["counts"] = {
        "source_train_rows": len(raw_train),
        "accepted_total": len(all_final),
        "dpo_train": len(train_pairs),
        "dpo_eval": len(eval_pairs),
        "rejected_invalid_candidates": 0,
        "manual_review_flagged_excluded": len(remaining_mr),
    }
    updated_manifest["category_counts"] = dict(sorted(Counter(r["category"] for r in all_final).items()))
    updated_manifest["rejection_source_counts"] = dict(sorted(Counter(r["rejection_source"] for r in all_final).items()))
    updated_manifest["schema_validation"] = {
        "all_accepted_schema_validated": all(r["schema_validated"] for r in all_final),
        "accepted_pass_rate_pct": 100.0,
    }
    updated_manifest["prompt_overlap_verified_zero"] = True
    updated_manifest["token_length_stats"] = {
        "max_prompt_length_limit": max_prompt_length,
        "max_completion_length_limit": max_completion_length,
        "max_length_limit": max_length,
        "prompt_tokens": _summarize_lengths(prompt_lens),
        "chosen_tokens": _summarize_lengths(chosen_lens),
        "rejected_tokens": _summarize_lengths(rejected_lens),
        "max_pair_total_tokens": _summarize_lengths(total_lens),
    }
    updated_manifest["manual_review_flagged"] = remaining_mr
    updated_manifest["phase_4_9_rollout_curation"] = {
        "source_rollouts_file": str(rollouts_path),
        "source_rollouts_sha256": sha256_file(rollouts_path),
        "added_sft_rollout_rows": added_indices,
        "upgraded_existing_rows": [APPROVED_PHASE_4_9_UPGRADE_ROW],
        "cleared_manual_review_rows_audited_clean": sorted(cleared_mr),
        "excluded_audit_rows": list(EXCLUDED_PHASE_4_9_AUDIT_ROWS),
        "remaining_1324_rollout_candidates_added": 0,
    }
    updated_manifest["pair_dataset_hashes"] = {
        "dpo_pairs_train": sha256_file(train_out),
        "dpo_pairs_eval": sha256_file(eval_out),
    }
    manifest_out.write_text(json.dumps(updated_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return {
        "manifest": updated_manifest,
        "train_out": train_out,
        "eval_out": eval_out,
        "manifest_out": manifest_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and validate DPO preference pairs strictly from train.jsonl.")
    parser.add_argument("--train", default=str(DEFAULT_TRAIN_PATH))
    parser.add_argument("--checksums", default=str(DEFAULT_CHECKSUMS_PATH))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument(
        "--out-rollouts",
        default=None,
        help="Optional custom output path when using --generate-rollouts (default: <out-dir>/sft_rollouts_train.jsonl).",
    )
    parser.add_argument("--rollouts-file", default=None, help="Optional JSONL of SFT V1 rollouts generated on Colab.")
    parser.add_argument("--generate-rollouts", action="store_true", help="Generate SFT V1 rollouts on Colab GPU before pairing.")
    parser.add_argument(
        "--categories",
        nargs="+",
        default=None,
        help="Optional source categories for rollout generation (hf_hermes, refusal, synth_tool_call, synth_json_extract).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=DEFAULT_ROLLOUT_MAX_NEW_TOKENS,
        help="Maximum generated tokens per rollout (default: 512).",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional cap on number of filtered rows during rollout generation.",
    )
    parser.add_argument(
        "--do-sample",
        action="store_true",
        help="Enable sampling instead of greedy deterministic decoding (off by default).",
    )
    parser.add_argument(
        "--build-pairs",
        action="store_true",
        help="When combined with --generate-rollouts, also rebuild DPO pair artifacts afterward.",
    )
    parser.add_argument(
        "--finalize-phase-4-9",
        action="store_true",
        help="Finalize Phase 4.9 DPO dataset by adding 7 audited SFT rollouts and upgrading Row 1184 in train split only.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting existing rollout or DPO preference files.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    train_path = guard_only_train_path(args.train)
    out_dir = Path(args.out_dir)

    if args.finalize_phase_4_9:
        rollouts_src = Path(args.rollouts_file) if args.rollouts_file else (out_dir / "sft_rollouts_train.jsonl")
        fin = finalize_dpo_phase_4_9(
            train_path=train_path,
            checksums_path=Path(args.checksums) if args.checksums else None,
            dpo_dir=out_dir,
            rollouts_path=rollouts_src,
            local_files_only=args.local_files_only,
        )
        print(json.dumps(fin["manifest"]["counts"], indent=2))
        print("Category counts:", json.dumps(fin["manifest"]["category_counts"], indent=2))
        print("Rejection sources:", json.dumps(fin["manifest"]["rejection_source_counts"], indent=2))
        print("Hashes:", json.dumps(fin["manifest"]["pair_dataset_hashes"], indent=2))
        return

    rollouts_path = Path(args.rollouts_file) if args.rollouts_file else None
    if args.generate_rollouts:
        target_rollouts_path = Path(args.out_rollouts) if args.out_rollouts else (out_dir / "sft_rollouts_train.jsonl")
        rollouts_path = generate_sft_rollouts(
            train_path=train_path,
            out_rollouts_path=target_rollouts_path,
            max_rows=args.max_rows,
            categories=args.categories,
            max_new_tokens=args.max_new_tokens,
            do_sample=args.do_sample,
            seed=args.seed,
            overwrite=args.overwrite,
        )
        if not args.build_pairs:
            return

    result = build_preference_dataset(
        train_path=train_path,
        checksums_path=Path(args.checksums) if args.checksums else None,
        rollouts_path=rollouts_path,
        seed=args.seed,
        local_files_only=args.local_files_only,
    )
    paths = save_dpo_artifacts(result, out_dir=out_dir, overwrite=args.overwrite)
    print(json.dumps(result["manifest"]["counts"], indent=2))
    print("Category counts:", json.dumps(result["manifest"]["category_counts"], indent=2))
    print("Rejection sources:", json.dumps(result["manifest"]["rejection_source_counts"], indent=2))
    print("Saved:", {k: str(v) for k, v in paths.items()})


if __name__ == "__main__":
    main()
