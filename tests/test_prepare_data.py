"""Regression tests for scripts/prepare_data.py."""

import copy
import json
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.prepare_data as prepare_data  # noqa: E402


def _template_indices_for(tool_name: str) -> list[int]:
    return [
        i
        for i, tpl in enumerate(prepare_data.TOOL_CALL_TEMPLATES)
        if tpl[1] == tool_name
    ]


def test_send_email_prompt_and_answer_consistency(monkeypatch):
    """Email recipient, subject, and body in prompt must match assistant JSON."""
    email_indices = _template_indices_for("send_email")
    assert email_indices

    random.seed(123)
    for _ in range(50):
        idx = email_indices[0]
        monkeypatch.setattr(
            prepare_data.random,
            "randrange",
            lambda n, _idx=idx: _idx if n == len(prepare_data.TOOL_CALL_TEMPLATES) else random.Random().randrange(n),
        )
        row = prepare_data.gen_tool_call_row()
        user_prompt = row["messages"][1]["content"]
        asst = json.loads(row["messages"][2]["content"])

        assert asst["tool"] == "send_email"
        params = asst["parameters"]
        expected_prompt = (
            f"Send an email to {params['to']} "
            f"with subject '{params['subject']}' "
            f"saying: {params['body']}"
        )
        assert user_prompt == expected_prompt


def test_business_class_flight_sets_seat_class(monkeypatch):
    """Business-class flight prompts must include seat_class='business'."""
    flight_indices = _template_indices_for("book_flight")
    biz_indices = [
        i
        for i in flight_indices
        if "business" in prepare_data.TOOL_CALL_TEMPLATES[i][0].lower()
    ]
    std_indices = [
        i
        for i in flight_indices
        if "business" not in prepare_data.TOOL_CALL_TEMPLATES[i][0].lower()
    ]
    assert biz_indices and std_indices

    # Verify tool schema is intact
    flight_schema = prepare_data.TOOL_SCHEMAS["book_flight"]["parameters"]
    assert "seat_class" in flight_schema
    assert "business" in flight_schema["seat_class"]["enum"]

    random.seed(456)
    for _ in range(30):
        idx = biz_indices[0]
        monkeypatch.setattr(
            prepare_data.random,
            "randrange",
            lambda n, _idx=idx: _idx,
        )
        row = prepare_data.gen_tool_call_row()
        user_prompt = row["messages"][1]["content"]
        asst = json.loads(row["messages"][2]["content"])

        assert "business class" in user_prompt.lower()
        assert asst["tool"] == "book_flight"
        assert asst["parameters"]["seat_class"] == "business"
        assert asst["parameters"]["origin"] != asst["parameters"]["destination"]

    # Non-business template should still produce valid book_flight JSON
    idx = std_indices[0]
    monkeypatch.setattr(prepare_data.random, "randrange", lambda n, _idx=idx: _idx)
    row = prepare_data.gen_tool_call_row()
    asst = json.loads(row["messages"][2]["content"])
    assert asst["tool"] == "book_flight"
    assert "seat_class" not in asst["parameters"]


def test_calendar_end_datetime_after_start_datetime(monkeypatch):
    """Calendar event end_time must be strictly later than start_time."""
    cal_indices = _template_indices_for("create_calendar_event")
    assert len(cal_indices) >= 2

    random.seed(789)
    for idx in cal_indices:
        monkeypatch.setattr(
            prepare_data.random,
            "randrange",
            lambda n, _idx=idx: _idx,
        )
        for _ in range(30):
            row = prepare_data.gen_tool_call_row()
            user_prompt = row["messages"][1]["content"]
            asst = json.loads(row["messages"][2]["content"])

            assert asst["tool"] == "create_calendar_event"
            params = asst["parameters"]
            start_dt = datetime.strptime(params["start_time"], "%Y-%m-%dT%H:%M:%S")
            end_dt = datetime.strptime(params["end_time"], "%Y-%m-%dT%H:%M:%S")

            assert end_dt > start_dt
            assert end_dt - start_dt == timedelta(hours=1)
            assert params["start_time"] in user_prompt
            assert params["end_time"] in user_prompt


def test_duplicate_detection_uses_content_fingerprints_across_splits():
    """Distinct Python objects with identical content must be flagged across splits."""
    row_a = prepare_data._msg("What's the weather like in Tokyo?", {"tool": "get_weather", "parameters": {"location": "Tokyo"}})
    row_b = prepare_data._msg("What's the weather like in Paris?", {"tool": "get_weather", "parameters": {"location": "Paris"}})
    row_c = prepare_data._msg("What's the weather like in Berlin?", {"tool": "get_weather", "parameters": {"location": "Berlin"}})
    row_a_clone = copy.deepcopy(row_a)

    assert id(row_a) != id(row_a_clone)
    assert prepare_data.row_fingerprint(row_a) == prepare_data.row_fingerprint(row_a_clone)
    assert prepare_data.row_fingerprint(row_a) != prepare_data.row_fingerprint(row_b)

    # Cross-split duplicate (train vs test) with distinct object IDs
    dup_errors = prepare_data.find_split_duplicates([row_a], [row_b], [row_a_clone])
    assert len(dup_errors) == 1
    assert "test/Row 0" in dup_errors[0]
    assert "train[0]" in dup_errors[0]

    with pytest.raises(SystemExit) as exc_info:
        prepare_data.validate_splits([row_a], [row_b], [row_a_clone])
    assert exc_info.value.code == 1

    # Within-split duplicate
    within_errors = prepare_data.find_split_duplicates([row_a, row_a_clone], [row_b], [row_c])
    assert len(within_errors) == 1
    assert "train/Row 1" in within_errors[0]

    # split_dataset itself should reject duplicate content even for distinct dict objects
    distinct_objects_with_dup = [
        copy.deepcopy(r)
        for r in [row_a, row_b, row_c, row_a, row_b, row_c, row_a, row_b, row_c, row_a]
    ]
    with pytest.raises(AssertionError, match="duplicate row content"):
        prepare_data.split_dataset(distinct_objects_with_dup)


def test_full_synthetic_pipeline_no_duplicates_and_valid_json(monkeypatch):
    """Full 2,500-row pipeline produces valid JSON, expected splits, and zero duplicates."""
    monkeypatch.setattr(prepare_data, "try_load_hf_dataset", lambda n_rows: [])
    random.seed(prepare_data.SEED)

    all_rows = prepare_data.build_dataset()
    assert len(all_rows) == prepare_data.TARGET_ROWS

    train, val, test = prepare_data.split_dataset(all_rows)
    assert len(train) == prepare_data.TRAIN_SIZE
    assert len(val) == prepare_data.VAL_SIZE
    assert len(test) == prepare_data.TEST_SIZE

    # Passes schema + cross-split uniqueness checks without exiting
    prepare_data.validate_splits(train, val, test)
    assert prepare_data.find_split_duplicates(train, val, test) == []

    # Verify every row has valid JSON assistant output (no markdown fences) and expected format
    for row in train + val + test:
        msgs = row["messages"]
        assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
        assert msgs[0]["content"] == prepare_data.SYSTEM_PROMPT
        raw_asst = msgs[2]["content"]
        assert not raw_asst.strip().startswith("```")
        parsed = json.loads(raw_asst)
        assert isinstance(parsed, dict)
