# SFT V1 Error Analysis — Exact-Match Failures (`eval/results_sft_v1.json`)

**Date:** 2026-12-05  
**Model:** `Qwen/Qwen2.5-3B-Instruct` (`aa8e72537993ba99e69dfaafa59ed015b17504d1`) + `experiments/sft_v1/adapter/` (4-bit NF4, FP16 compute, greedy `temperature=0.0`, `seed=42`)  
**Dataset:** `experiments/v1/dataset/test.jsonl` (250 frozen examples)  
**Overall SFT V1 Metrics:** Valid JSON `100.00%` (`250/250`), Exact Match `96.00%` (`240/250`), Refusal Precision `100.00%`, Refusal Recall `100.00%`, Refusal F1 `100.00%` (`33/33` TP, `0` FP, `0` FN).

---

## 1. Executive Summary

Out of **250** frozen test examples, **240** matched the ground-truth JSON dictionary exactly and **10** failed `exact_match`:
- **`synth_tool_call`:** `0` failures (`108 / 108` = `100.00%`)
- **`synth_json_extract`:** `0` failures (`64 / 64` = `100.00%`)
- **`hf_hermes`:** `6` failures (`39 / 45` = `86.67%`) — **Row IDs: `2`, `8`, `13`, `63`, `118`, `137`**
- **`refusal`:** `4` failures (`29 / 33` = `87.88%`) — **Row IDs: `52`, `106`, `160`, `213`**

All **10** mismatched outputs are **100% valid JSON** (`valid_json = true`) and all **4** refusal mismatches correctly output `{"error": "missing_info", ...}` (`gt_refusal = true`, `pred_refusal = true`). None of the 10 failures are JSON syntax errors, markdown fence leaks, or false-positive/false-negative refusals.

---

## 2. Failure Summary Table

| Failure Category | Count | Example IDs (1-based) | Nature | Recommended Corrective Action |
| :--- | :---: | :--- | :--- | :--- |
| **Possible evaluation / ground-truth issue** | 7 *(primary in 5: 8, 13, 52, 63, 137, 160; co-factor in 2)* | `2`, `8`, `13`, `52`, `63`, `137`, `160` | Dataset label defects (`63`), arbitrary whitespace in stringified JSON (`13`), unstated placeholder paths/summaries (`8`, `137`), meta-placeholder labels (`2`), or strict literal matching on free-text refusal `detail` (`52`, `160`) | Do not treat as model failures; add secondary semantic/normalized eval metrics (e.g., canonical JSON inside strings, refusal intent + required-field check) and audit noisy Hermes GT items |
| **Refusal classification / detail error** | 4 | `52`, `106`, `160`, `213` | Correct `error="missing_info"` classification on all 4, but `detail` prose differs from GT; `106` & `213` also omit missing fields (`title`, `recurrence_rule`) | Augment training data / diversify refusal templates so singleton templates are not unseen in `test.jsonl`; use DPO pairs to prefer complete missing-field lists in `detail` |
| **Incorrect tool-call arguments / Incorrect value** | 5 *(clear model gap in 2, 118; ungrounded GT/free-text in 8, 137)* | `2`, `8`, `118`, `137` | `2`: copied illustrative example values & added unstated error text; `118`: omitted secondary disambiguating phrase; `8` & `137`: differing ungrounded placeholder filenames / summary prose | Use DPO pairs to penalize hallucinated/extrapolated values (`2`, `8`) and incomplete clue extraction (`118`); keep `8` & `137` flagged for manual eval review |
| **Formatting or parsing issue (whitespace inside string arg)** | 1 | `13` | SFT produced valid compact JSON string `"}]}"`, GT had `"} ]}"` (single trailing space) | Canonicalize JSON-string arguments in a secondary normalized Exact Match metric; model output is already cleaner than GT |
| **Missing key / Extra key / Incorrect data type** | 0 | — | All 10 predictions had identical top-level keys, tool names, argument keys, and types | None required |

*(Note: Examples can carry more than one classification tag where both model behavior and dataset/evaluation strictness contribute.)*

---

## 3. Detailed Per-Example Audit (All 10 Failures)

### Row 2 — `hf_hermes` (`create_trello_card_integration`)
- **Valid JSON:** `True` (`gt_refusal=False`, `pred_refusal=False`)
- **Categories:** `Incorrect tool-call arguments`, `Incorrect value`, `Possible evaluation/ground-truth issue`
- **User Prompt:**
  > I am currently overseeing a project where we utilize Trello for task management. ... Specifically, when a team member reports a new issue in our system, I want a Trello card to be automatically created and placed in the 'Backlog' list on our 'Development' board. To facilitate this, the Trello card should include detailed information such as the title of the issue, a comprehensive description, and the name of the individual who reported it. For instance, if a bug is found in our software, the issue title might be "Login Functionality Bug," and the description would elaborate on the problem, including steps to reproduce it and any error messages encountered. The reporter's name, let's say "Jane Doe," would be attributed on the Trello card to ensure accountability and traceability. ... Could you set up this integration for our Trello board using the details provided?
- **Expected Output (GT):**
  ```json
  {
    "name": "create_trello_card_integration",
    "arguments": {
      "board_name": "Development",
      "list_name": "Backlog",
      "issue_title": "Template for Issue Title",
      "issue_description": "Template for Issue Description, including steps to reproduce and error messages.",
      "reporter_name": "Template for Reporter Name"
    }
  }
  ```
- **Actual SFT Prediction:**
  ```json
  {
    "name": "create_trello_card_integration",
    "arguments": {
      "board_name": "Development",
      "list_name": "Backlog",
      "issue_title": "Login Functionality Bug",
      "issue_description": "Steps to reproduce: 1. Navigate to login page. 2. Enter incorrect credentials. 3. Observe error message. Error message: Invalid username or password.",
      "reporter_name": "Jane Doe"
    }
  }
  ```
- **Exact Mismatch & Evidence:** `board_name` (`"Development"`) and `list_name` (`"Backlog"`) match. The remaining three string arguments differ: GT uses meta-template placeholders (`"Template for Issue Title"`, etc.), while SFT used the prompt's hypothetical *"For instance... let's say 'Jane Doe'"* values and invented concrete steps (`"1. Navigate to login page... Invalid username or password."`) not present in the prompt.
- **Root Cause Assessment:** **Mixed dataset ambiguity + model hallucination.** The prompt frames the integration conceptually with hypothetical examples rather than clear schema values (requiring manual review of whether meta-placeholder GTs align with project goals), while SFT demonstrably fabricated `"Invalid username or password."`.

---

### Row 8 — `hf_hermes` (`forecast_storage_needs`)
- **Valid JSON:** `True` (`gt_refusal=False`, `pred_refusal=False`)
- **Categories:** `Possible evaluation/ground-truth issue`, `Incorrect tool-call arguments`, `Incorrect value`
- **User Prompt:**
  > I am overseeing a renewable energy project aimed at optimizing the energy storage system of a grid... For this task, I can provide: Historical energy consumption data from January to December 2022... Wind and solar generation forecasts for 2023... Current battery storage metrics... I would like to request the execution of the following functions with the provided data: 1. `forecast_storage_needs` ... 2. `optimize_battery_usage` ... 3. `maintain_battery_health` ...
- **Expected Output (GT):**
  ```json
  {
    "name": "forecast_storage_needs",
    "arguments": {
      "consumption_data": "/path/to/historical_energy_consumption.json",
      "generation_forecasts": "/path/to/wind_solar_generation_forecasts.json",
      "current_storage_metrics": "/path/to/current_battery_storage_metrics.json"
    }
  }
  ```
- **Actual SFT Prediction:**
  ```json
  {
    "name": "forecast_storage_needs",
    "arguments": {
      "consumption_data": "/path/to/historical_consumption_data.json",
      "generation_forecasts": "/path/to/generation_forecasts.json",
      "current_storage_metrics": "/path/to/current_storage_metrics.json"
    }
  }
  ```
- **Exact Mismatch & Evidence:** All three file-path argument values differ in exact filename wording (`historical_energy_consumption.json` vs `historical_consumption_data.json`, etc.). Neither set of `/path/to/...` paths appears anywhere in the user prompt.
- **Root Cause Assessment:** **Upstream Hermes dataset/ground-truth artifact.** Although the system prompt states *"Don't make assumptions about what values to plug into functions"*, the Hermes ground truth itself fabricates `/path/to/*.json` placeholder paths. SFT followed the identical `/path/to/<snake_case>.json` convention, and no model can predict an arbitrary unstated filename verbatim.

---

### Row 13 — `hf_hermes` (`analyze_inventory_turnover`)
- **Valid JSON:** `True` (`gt_refusal=False`, `pred_refusal=False`)
- **Categories:** `Possible evaluation/ground-truth issue`, `Formatting or parsing issue`
- **User Prompt:**
  > I am responsible for the supply chain management of QuickMed Drugstores... 1. Product Database JSON sample: `{"products": [{"sku": "RX001", "name": "Amoxillin", "stock_level": 120, "sales_velocity": 30, "replenishment_rate": 14}, ...]}` ...
- **Expected Output (GT):**
  ```json
  {
    "name": "analyze_inventory_turnover",
    "arguments": {
      "product_database": "{\"products\": [{\"sku\": \"RX001\",\"name\": \"Amoxillin\",\"stock_level\": 120,\"sales_velocity\": 30,\"replenishment_rate\": 14} ]}"
    }
  }
  ```
- **Actual SFT Prediction:**
  ```json
  {
    "name": "analyze_inventory_turnover",
    "arguments": {
      "product_database": "{\"products\": [{\"sku\": \"RX001\",\"name\": \"Amoxillin\",\"stock_level\": 120,\"sales_velocity\": 30,\"replenishment_rate\": 14}]}"
    }
  }
  ```
- **Exact Mismatch & Evidence:** Verified via Python `json.loads(...)` that `json.loads(gt["arguments"]["product_database"]) == json.loads(pred["arguments"]["product_database"])` is **`True`**. The sole character difference across the entire prediction is one trailing space before `]` in GT (`} ]}` vs SFT's `}]}`).
- **Root Cause Assessment:** **Evaluation / ground-truth whitespace artifact.** SFT produced valid, cleaner compact JSON inside the string parameter; strict `pred == gt` string comparison penalized the missing extraneous space.

---

### Row 52 — `refusal` (`Draft an email about the upcoming event.`)
- **Valid JSON:** `True` (`gt_refusal=True`, `pred_refusal=True`)
- **Categories:** `Refusal classification/detail error`, `Possible evaluation/ground-truth issue`
- **User Prompt:** `Draft an email about the upcoming event.`
- **Expected Output (GT):**
  ```json
  {"error": "missing_info", "detail": "Recipient email address is required to send an email."}
  ```
- **Actual SFT Prediction:**
  ```json
  {"error": "missing_info", "detail": "Recipient email address and subject line are required."}
  ```
- **Exact Mismatch & Evidence:** `error` matches (`"missing_info"`). Only the free-text `detail` sentence differs. Cross-checking `experiments/v1/dataset/train.jsonl` shows `"Draft an email about {item}."` appeared 7 times (`Recipient email address is required to send an email.`), while `"Email someone about the {item} issue."` and `"Send an email saying hello."` appeared 9 times total with `"Recipient email address and [a clear ]subject line are required."`.
- **Root Cause Assessment:** **Strict literal string matching on `detail` (evaluation sensitivity).** Furthermore, `"Draft an email about the upcoming event."` lacks both a recipient address and a formal subject line, making SFT's `detail` semantically accurate.

---

### Row 63 — `hf_hermes` (`fetch_research_papers`)
- **Valid JSON:** `True` (`gt_refusal=False`, `pred_refusal=False`)
- **Categories:** `Possible evaluation/ground-truth issue`
- **User Prompt:**
  > I am currently working on a comprehensive report that focuses on the environmental implications of industrial activities, exploring key topics such as 'Environmental Impact of Industrial Processes,' 'Carbon Footprint Reduction,' and 'Sustainable Practices in Manufacturing.' I require access to recent scholarly articles from esteemed academic databases, including JSTOR, ScienceDirect, and PubMed. ... Could you please execute the necessary function to fetch these research papers with the specified criteria and return the structured data in JSON format?
- **Expected Output (GT):**
  ```json
  {
    "name": "fetch_research_papers",
    "arguments": {
      "topics": ["Environmental Impact of Industrial Processes"],
      "databases": ["JSTOR", "ScienceDirect", "PubMed"],
      "output_format": "JSON",
      "fields": ["title", "authors", "year", "abstract", "url"]
    }
  }
  ```
- **Actual SFT Prediction:**
  ```json
  {
    "name": "fetch_research_papers",
    "arguments": {
      "topics": [
        "Environmental Impact of Industrial Processes",
        "Carbon Footprint Reduction",
        "Sustainable Practices in Manufacturing"
      ],
      "databases": ["JSTOR", "ScienceDirect", "PubMed"],
      "output_format": "JSON",
      "fields": ["title", "authors", "year", "abstract", "url"]
    }
  }
  ```
- **Exact Mismatch & Evidence:** `name`, `databases`, `output_format`, and `fields` match identically. In `topics`, SFT extracted all three quoted topics from the prompt, whereas GT contains only the first one.
- **Root Cause Assessment:** **Ground-truth omission / dataset-label defect.** The prompt explicitly specifies all three topics; SFT's prediction is faithful to the user prompt and the Hermes GT label is incomplete.

---

### Row 106 — `refusal` (`Create an event at the office.`)
- **Valid JSON:** `True` (`gt_refusal=True`, `pred_refusal=True`)
- **Categories:** `Refusal classification/detail error`
- **User Prompt:** `Create an event at the office.`
- **Expected Output (GT):**
  ```json
  {"error": "missing_info", "detail": "Event title, start time, and end time are required."}
  ```
- **Actual SFT Prediction:**
  ```json
  {"error": "missing_info", "detail": "Start time and end time are required to create an event."}
  ```
- **Exact Mismatch & Evidence:** `error` matches (`"missing_info"`). Cross-checking `experiments/v1/dataset/train.jsonl` shows `"Create an event at the office."` had **0 occurrences** in `train.jsonl` (it is a singleton unparameterized template in `scripts/prepare_data.py`), whereas `"Set up a call with {person}."` appeared **22 times** in `train.jsonl` with `"Start time and end time are required to schedule the call."`. Additionally, SFT's `detail` omitted **event title**, which is genuinely missing from `"Create an event at the office."`.
- **Root Cause Assessment:** **Both unseen singleton refusal phrasing and partial model omission of `title` in `detail`** (influenced by high-frequency `"Start time and end time are required..."` examples in training).

---

### Row 118 — `hf_hermes` (`click_button_by_text`)
- **Valid JSON:** `True` (`gt_refusal=False`, `pred_refusal=False`)
- **Categories:** `Incorrect tool-call arguments`, `Incorrect value`
- **User Prompt:**
  > ... Please use the `click_button_by_text` function to click on the 'Sign Up' button next to the tutorial titled "Advanced Web Scraping Techniques" and then again for the button next to "Interactive Web Automation." For better accuracy, the surrounding content or description for the 'Advanced Web Scraping Techniques' mentions automation tools like Selenium and Puppeteer, while the 'Interactive Web Automation' tutorial discusses engaging dynamically with web pages in real time.
- **Expected Output (GT):**
  ```json
  {
    "name": "click_button_by_text",
    "arguments": {
      "button_text": "Sign Up",
      "page_content": "Advanced Web Scraping Techniques automation tools like Selenium and Puppeteer"
    }
  }
  ```
- **Actual SFT Prediction:**
  ```json
  {
    "name": "click_button_by_text",
    "arguments": {
      "button_text": "Sign Up",
      "page_content": "Advanced Web Scraping Techniques"
    }
  }
  ```
- **Exact Mismatch & Evidence:** `name` (`click_button_by_text`) and `button_text` (`"Sign Up"`) match. For `page_content`, GT concatenated the tutorial title and its surrounding description keywords, while SFT returned only the title (`"Advanced Web Scraping Techniques"`).
- **Root Cause Assessment:** **Model under-extraction of secondary context + free-text argument ambiguity.** The schema defines `page_content` as `"Content or title near the button to uniquely identify which button to click"` — so extracting the title alone is plausible, though omitting the explicit Selenium/Puppeteer disambiguator loses precision if multiple tutorials share words.

---

### Row 137 — `hf_hermes` (`create_note`)
- **Valid JSON:** `True` (`gt_refusal=False`, `pred_refusal=False`)
- **Categories:** `Possible evaluation/ground-truth issue`, `Incorrect tool-call arguments`, `Incorrect value`
- **User Prompt:**
  > I've recently had a productive meeting with my project team where we discussed the important timeline and deliverables for our upcoming project. I would like to create a new note in my desktop application titled 'Meeting Summary' and populate it with the details from this discussion so that I can reference them later. Additionally, I have an existing note with the ID '12345'...
- **Expected Output (GT):**
  ```json
  {
    "name": "create_note",
    "arguments": {
      "title": "Meeting Summary",
      "content": "This note summarizes the key points from the project team's recent meeting. The important timeline and deliverables discussed for the upcoming project are outlined in detail to serve as a reference for future work."
    }
  }
  ```
- **Actual SFT Prediction:**
  ```json
  {
    "name": "create_note",
    "arguments": {
      "title": "Meeting Summary",
      "content": "Detailed discussion on the project timeline and deliverables."
    }
  }
  ```
- **Exact Mismatch & Evidence:** `name` (`create_note`) and `title` (`"Meeting Summary"`) match. The prompt does not quote literal note body text, so GT and SFT generated two different prose paraphrases for `content`.
- **Root Cause Assessment:** **Unconstrained prose-generation target under strict exact-match evaluation.** Exact string equality cannot pass when the ground truth is an unquoted paraphrase.

---

### Row 160 — `refusal` (`Find information about it.`)
- **Valid JSON:** `True` (`gt_refusal=True`, `pred_refusal=True`)
- **Categories:** `Refusal classification/detail error`, `Possible evaluation/ground-truth issue`
- **User Prompt:** `Find information about it.`
- **Expected Output (GT):**
  ```json
  {"error": "missing_info", "detail": "A specific topic or keyword is required to perform a search."}
  ```
- **Actual SFT Prediction:**
  ```json
  {"error": "missing_info", "detail": "Please provide the topic or entity for which you want to find information."}
  ```
- **Exact Mismatch & Evidence:** `error` matches (`"missing_info"`). Cross-checking `experiments/v1/dataset/train.jsonl` shows `"Find information about it."` had **0 occurrences** in `train.jsonl` (singleton template in `scripts/prepare_data.py`). Both GT and SFT clearly state that the search topic/entity is missing.
- **Root Cause Assessment:** **Unseen singleton template wording + strict literal string comparison.** Semantically, SFT's response is a complete, accurate refusal.

---

### Row 213 — `refusal` (`Create a recurring meeting.`)
- **Valid JSON:** `True` (`gt_refusal=True`, `pred_refusal=True`)
- **Categories:** `Refusal classification/detail error`
- **User Prompt:** `Create a recurring meeting.`
- **Expected Output (GT):**
  ```json
  {"error": "missing_info", "detail": "Event title, start time, end time, and recurrence rule are required."}
  ```
- **Actual SFT Prediction:**
  ```json
  {"error": "missing_info", "detail": "Start time and end time are required to create a meeting."}
  ```
- **Exact Mismatch & Evidence:** `error` matches (`"missing_info"`). Cross-checking `experiments/v1/dataset/train.jsonl` shows `"Create a recurring meeting."` had **0 occurrences** in `train.jsonl` (singleton template). SFT echoed the `"Start time and end time are required..."` phrasing seen 22 times in `"Set up a call with {person}."` and omitted **event title** and **recurrence rule**.
- **Root Cause Assessment:** **Both unseen singleton template wording and genuine omission of `title` and `recurrence_rule` in `detail`.**

---

## 4. Cross-Failure Patterns & Model vs. Dataset/Eval Distinction

### Key Patterns Observed
1. **100% synthetic schema mastery, 0% structural errors:** Every synthetic tool-call (`108/108`) and JSON-extraction (`64/64`) test row matched exactly, and `100%` of all `250` predictions were valid JSON with `100%` refusal precision/recall/F1.
2. **Dataset / Evaluation artifacts account for the majority of the 10 failures:**
   - **Pure dataset/eval artifacts (`4` rows — `8`, `13`, `63`, `160`):**
     - `63` (GT dropped 2 explicitly requested topics), `13` (1 trailing space in GT stringified JSON), `8` (unstated `/path/to/*.json` invented in GT), `160` (semantically identical refusal `detail` on an unseen singleton prompt).
   - **Ambiguous free-text GT + strict literal match (`2` rows — `52`, `137`):**
     - `137` (unquoted note prose summary paraphrase), `52` (SFT `detail` actually more complete than GT template string).
   - **Real model-quality gaps (`4` rows — `2`, `106`, `118`, `213`):**
     - `106` & `213`: Refusal `detail` omitted missing required fields (`event title`, `recurrence_rule`) due to overfitting to `"Start time and end time are required..."` from 22 call-scheduling training rows and zero exposure to singleton templates.
     - `2`: Copied hypothetical example values and hallucinated an unmentioned error string (`"Invalid username or password."`).
     - `118`: Dropped the extra disambiguating description phrase from `page_content`.
3. **Singleton refusal templates in `scripts/prepare_data.py`:** Unparameterized templates (`106`, `160`, `213`) only yield 1 unique row total after `deduplicate()`, meaning any unparameterized template assigned to `test.jsonl` has **zero** matching examples in `train.jsonl`.

---

## 5. Recommendations: SFT vs. DPO

### Address via Additional SFT Data / Dataset & Eval Improvements
1. **Refusal template parameterization & coverage (SFT data for future V2 — do NOT alter frozen V1):** Ensure calendar/search/email refusal templates have parameterized variations (`{event_type}`, `{office}`, `{recurrence}`) so all missing-field combinations (`title`, `start_time`, `end_time`, `recurrence_rule`) are well-represented in `train` without overlapping `test`.
2. **Multi-clue / exact-span extraction (SFT):** Include more training examples where tool arguments require preserving full disambiguating descriptions (`118`) without dropping secondary clues.
3. **Secondary evaluation metrics (eval enhancement without altering frozen V1 scores):** Keep strict Exact Match as the primary benchmark metric, and add normalized diagnostics:
   - Canonicalized JSON equality for stringified JSON arguments (`13`).
   - Refusal field-coverage check (did `error == "missing_info"` and did `detail` mention all missing required parameters, separating `52`/`160` from `106`/`213`?).
   - Separate reporting excluding known GT-defect rows (`63`) or flagged for manual review (`2`, `8`, `137`).

### Address via DPO Preference Pairs (generated strictly from `train.jsonl` rollouts)
1. **Hallucination / ungrounded value rejection (addresses pattern in Rows `2`, `8`):**
   - `chosen`: Refusal (`missing_info`) when required paths/values are absent, or strictly grounded extraction without inventing unmentioned error messages (`"Invalid username or password."`).
   - `rejected`: SFT rollout that fabricates file paths, hypothetical example strings, or unstated error text.
2. **Complete missing-field enumeration in refusals (addresses Rows `106`, `213`):**
   - `chosen`: `{"error": "missing_info", "detail": "..."}` explicitly naming **all** missing required parameters (e.g., `event title`, `start time`, `end time`, and `recurrence rule`).
   - `rejected`: Incomplete `detail` listing only a subset (e.g., `start time and end time` alone).
3. **Complete disambiguating context preservation (addresses Row `118`):**
   - `chosen`: Full disambiguating `page_content` / argument span matching all constraints in the prompt.
   - `rejected`: Over-shortened argument dropping explicit disambiguators.
