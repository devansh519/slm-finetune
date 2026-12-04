"""
prepare_data.py
===============
Downloads a clean JSON / tool-calling dataset (~2 500 rows), augments it
with 15 % "missing-info refusal" examples, then writes three non-overlapping
splits to data/processed/:

    train.jsonl   (~80 % of total)
    val.jsonl     (~10 %)
    test.jsonl    (~10 %)

Every row uses the standard messages format:
    {"messages": [{"role": "system", ...},
                  {"role": "user",   ...},
                  {"role": "assistant", ...}]}

GEMINI.md rule: splits must NEVER overlap.

Usage (run from repo root):
    python scripts/prepare_data.py

Dependencies:
    pip install datasets huggingface_hub
"""

import hashlib
import json
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

# ---------------------------------------------------------------------------
# 0.  Paths
# ---------------------------------------------------------------------------
REPO_ROOT   = Path(__file__).resolve().parent.parent
RAW_DIR     = REPO_ROOT / "data" / "raw"
OUT_DIR     = REPO_ROOT / "data" / "processed"
RAW_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 1.  Config
# ---------------------------------------------------------------------------
SEED            = 42
TARGET_ROWS     = 2_500          # approximate total after augmentation
REFUSAL_FRAC    = 0.15           # 15 % missing-info refusals
TRAIN_FRAC      = 0.80
VAL_FRAC        = 0.10
# TEST_FRAC = 1 - TRAIN - VAL  = 0.10

# Split sizes (derived)
TRAIN_SIZE = int(TARGET_ROWS * TRAIN_FRAC)
VAL_SIZE   = int(TARGET_ROWS * VAL_FRAC)
TEST_SIZE  = TARGET_ROWS - TRAIN_SIZE - VAL_SIZE   # remainder

random.seed(SEED)

# ---------------------------------------------------------------------------
# 2.  System prompt used for every row
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are a precise tool-calling assistant. "
    "When the user's request is complete, respond ONLY with a valid JSON object "
    "matching the tool schema — no prose, no markdown fences. "
    "If required information is missing, respond with: "
    '{"error": "missing_info", "detail": "<what is missing>"}'
)

# ---------------------------------------------------------------------------
# 3.  Tool schemas (used by the tool-calling rows)
# ---------------------------------------------------------------------------
TOOL_SCHEMAS = {
    "get_weather": {
        "description": "Get current weather for a location.",
        "parameters": {
            "location": {"type": "string", "required": True},
            "unit":     {"type": "string", "enum": ["celsius", "fahrenheit"], "required": False},
        },
    },
    "book_flight": {
        "description": "Book a flight.",
        "parameters": {
            "origin":      {"type": "string", "required": True},
            "destination": {"type": "string", "required": True},
            "date":        {"type": "string", "required": True},
            "seat_class":  {"type": "string", "enum": ["economy", "business", "first"], "required": False},
        },
    },
    "search_web": {
        "description": "Search the web and return top results.",
        "parameters": {
            "query":       {"type": "string", "required": True},
            "num_results": {"type": "integer", "required": False},
        },
    },
    "send_email": {
        "description": "Send an email.",
        "parameters": {
            "to":      {"type": "string", "required": True},
            "subject": {"type": "string", "required": True},
            "body":    {"type": "string", "required": True},
        },
    },
    "create_calendar_event": {
        "description": "Create a calendar event.",
        "parameters": {
            "title":      {"type": "string", "required": True},
            "start_time": {"type": "string", "required": True},
            "end_time":   {"type": "string", "required": True},
            "location":   {"type": "string", "required": False},
        },
    },
    "get_stock_price": {
        "description": "Retrieve the latest stock price for a ticker symbol.",
        "parameters": {
            "ticker":    {"type": "string", "required": True},
            "currency":  {"type": "string", "required": False},
        },
    },
    "translate_text": {
        "description": "Translate text from one language to another.",
        "parameters": {
            "text":            {"type": "string", "required": True},
            "source_language": {"type": "string", "required": True},
            "target_language": {"type": "string", "required": True},
        },
    },
    "extract_entity": {
        "description": "Extract named entities (person, org, date, location) from text.",
        "parameters": {
            "text":        {"type": "string", "required": True},
            "entity_type": {"type": "string",
                            "enum": ["person", "organization", "date", "location", "all"],
                            "required": False},
        },
    },
}

# ---------------------------------------------------------------------------
# 4.  Template banks  (user prompt → assistant JSON)
# ---------------------------------------------------------------------------

# 4a. Tool-call examples  –  (user_template, tool_name, answer_dict)
TOOL_CALL_TEMPLATES = [
    # --- get_weather ---
    ("What's the weather like in {city}?",
     "get_weather",
     lambda c: {"tool": "get_weather", "parameters": {"location": c}}),

    ("Tell me the weather in {city} in fahrenheit.",
     "get_weather",
     lambda c: {"tool": "get_weather", "parameters": {"location": c, "unit": "fahrenheit"}}),

    ("Is it cold in {city} today?",
     "get_weather",
     lambda c: {"tool": "get_weather", "parameters": {"location": c}}),

    # --- book_flight ---
    ("Book me a flight from {origin} to {dest} on {date}.",
     "book_flight",
     lambda o, d, dt: {"tool": "book_flight",
                        "parameters": {"origin": o, "destination": d, "date": dt}}),

    ("I need a business class flight from {origin} to {dest} on {date}.",
     "book_flight",
     lambda o, d, dt: {"tool": "book_flight",
                        "parameters": {"origin": o, "destination": d,
                                       "date": dt, "seat_class": "business"}}),

    # --- search_web ---
    ("Search the web for {query}.",
     "search_web",
     lambda q: {"tool": "search_web", "parameters": {"query": q}}),

    ("Find me the top 5 results for {query}.",
     "search_web",
     lambda q: {"tool": "search_web", "parameters": {"query": q, "num_results": 5}}),

    # --- send_email ---
    ("Send an email to {email} with subject '{subject}' saying: {body}",
     "send_email",
     lambda e, s, b: {"tool": "send_email",
                       "parameters": {"to": e, "subject": s, "body": b}}),

    # --- create_calendar_event ---
    ("Schedule '{title}' from {start} to {end}.",
     "create_calendar_event",
     lambda t, s, e: {"tool": "create_calendar_event",
                       "parameters": {"title": t, "start_time": s, "end_time": e}}),

    ("Add an event '{title}' at {location} from {start} to {end}.",
     "create_calendar_event",
     lambda t, loc, s, e: {"tool": "create_calendar_event",
                             "parameters": {"title": t, "start_time": s,
                                            "end_time": e, "location": loc}}),

    # --- get_stock_price ---
    ("What is the current price of {ticker}?",
     "get_stock_price",
     lambda t: {"tool": "get_stock_price", "parameters": {"ticker": t}}),

    ("Get {ticker} stock price in USD.",
     "get_stock_price",
     lambda t: {"tool": "get_stock_price",
                "parameters": {"ticker": t, "currency": "USD"}}),

    # --- translate_text ---
    ("Translate '{text}' from {src} to {tgt}.",
     "translate_text",
     lambda tx, src, tgt: {"tool": "translate_text",
                             "parameters": {"text": tx, "source_language": src,
                                            "target_language": tgt}}),

    # --- extract_entity ---
    ("Extract all named entities from: {text}",
     "extract_entity",
     lambda tx: {"tool": "extract_entity",
                  "parameters": {"text": tx, "entity_type": "all"}}),

    ("Find the person names mentioned in: {text}",
     "extract_entity",
     lambda tx: {"tool": "extract_entity",
                  "parameters": {"text": tx, "entity_type": "person"}}),
]

# 4b. JSON extraction examples  –  (user_prompt, answer_dict)
JSON_EXTRACT_TEMPLATES = [
    ("Extract the user info: {name}, age {age}, lives in {city}.",
     lambda n, a, c: {"name": n, "age": a, "city": c}),

    ("Parse this order: Order #{order_id} for {qty} units of {item}.",
     lambda oid, qty, item: {"order_id": oid, "quantity": qty, "item": item}),

    ("Get the product details — name: {name}, price: ${price}, category: {cat}.",
     lambda n, p, c: {"name": n, "price": float(p), "category": c}),

    ("Log the event: user {user} logged in at {time} from IP {ip}.",
     lambda u, t, ip: {"user": u, "timestamp": t, "ip_address": ip}),

    ("Appointment info: patient {patient}, doctor {doctor}, date {date}, time {time}.",
     lambda p, d, dt, t: {"patient": p, "doctor": d, "date": dt, "time": t}),

    ("Invoice details: vendor {vendor}, amount ${amount}, due date {date}.",
     lambda v, a, d: {"vendor": v, "amount": float(a), "due_date": d}),

    ("Sensor reading — device: {device}, value: {val} {unit}, timestamp: {ts}.",
     lambda dev, val, unit, ts: {"device_id": dev, "value": float(val),
                                   "unit": unit, "timestamp": ts}),
]

# 4c. Refusal examples  –  (user_prompt_template, missing_field_label, detail_template)
# Templates may use {dest}, {item}, {vendor}, {lang}, {ticker}, {tool}, {person}
# as placeholders — filled in gen_refusal_row() from expanded pools.
REFUSAL_TEMPLATES = [
    # --- flight (missing origin / date / both) ---
    ("Book me a flight to {dest}.",
     "origin and date",
     "Origin airport and travel date are required to book a flight."),
    ("Get me a one-way ticket to {dest}.",
     "origin and date",
     "Please provide the departure airport and travel date to book a flight."),
    ("I want to fly to {dest} next week.",
     "origin, destination date",
     "Origin airport and exact travel date are required."),
    ("Reserve a seat on a flight to {dest} for {person}.",
     "origin, date",
     "Origin airport and travel date are required to complete the booking."),
    ("Book a {cls} class flight to {dest}.",
     "origin and date",
     "Origin airport and travel date are required to book a flight."),
    ("Find flights to {dest}.",
     "origin and date",
     "Departure city and travel date are required to search for flights."),

    # --- email (missing recipient / subject / body) ---
    ("Send an email saying hello.",
     "recipient, subject",
     "Recipient email address and subject line are required."),
    ("Email someone about the {item} issue.",
     "recipient email, subject",
     "Recipient email address and a clear subject line are required."),
    ("Draft an email about {item}.",
     "recipient",
     "Recipient email address is required to send an email."),
    ("Notify the team about {item}.",
     "recipient email addresses",
     "At least one recipient email address is required."),
    ("Send a follow-up email.",
     "recipient, subject, body",
     "Recipient email address, subject line, and message body are required."),

    # --- weather (missing location) ---
    ("What's the weather?",
     "location",
     "A location is required to retrieve weather information."),
    ("Is it going to rain?",
     "location",
     "A location is required to check the weather forecast."),
    ("Should I bring an umbrella?",
     "location",
     "Please specify a location so I can check the weather."),
    ("What's the temperature like?",
     "location",
     "A city or location name is required to look up the temperature."),

    # --- translate (missing source language) ---
    ("Translate '{phrase}' to {lang}.",
     "source_language",
     "Source language is required for translation."),
    ("How do you say '{phrase}' in {lang}?",
     "source_language",
     "Please specify the source language so I can translate the phrase."),
    ("Convert this text to {lang}.",
     "text content and source_language",
     "The text to translate and its source language are both required."),

    # --- search (missing / empty query) ---
    ("Search for something.",
     "query",
     "A search query is required."),
    ("Look it up online.",
     "query",
     "A specific search query is required."),
    ("Find information about it.",
     "query",
     "A specific topic or keyword is required to perform a search."),
    ("Can you search the web?",
     "query",
     "Please provide a search query."),

    # --- calendar (missing title / times) ---
    ("Schedule a meeting.",
     "title, start_time, end_time",
     "Event title, start time, and end time are required to create a calendar event."),
    ("Add something to my calendar.",
     "title, start_time, end_time",
     "Event title, start time, and end time are required."),
    ("Block some time for {item}.",
     "start_time, end_time",
     "Start time and end time are required to create a calendar block."),
    ("Set up a call with {person}.",
     "start_time, end_time",
     "Start time and end time are required to schedule the call."),
    ("Create a recurring meeting.",
     "title, start_time, end_time, recurrence_rule",
     "Event title, start time, end time, and recurrence rule are required."),

    # --- stock (missing ticker) ---
    ("Get the stock price.",
     "ticker",
     "A stock ticker symbol is required."),
    ("How is the market doing?",
     "ticker",
     "A specific ticker symbol is required to retrieve a stock price."),
    ("What's the share price?",
     "ticker",
     "Please provide a ticker symbol to look up the share price."),
    ("Check {vendor}'s stock.",
     "ticker symbol",
     "A valid stock ticker symbol is required (company name alone is not sufficient)."),

    # --- entity extraction (missing text) ---
    ("Extract entities.",
     "text",
     "Input text is required for entity extraction."),
    ("Find the people mentioned.",
     "text",
     "Please provide the text to extract person names from."),
    ("Pull out all the dates.",
     "text",
     "Input text is required to extract dates."),
    ("Identify organizations in it.",
     "text",
     "Please provide the text in which to identify organizations."),

    # --- multi-field / ambiguous ---
    ("Book a business class ticket.",
     "origin, destination, date",
     "Origin, destination, and travel date are required to book a flight."),
    ("Create an event at the office.",
     "title, start_time, end_time",
     "Event title, start time, and end time are required."),
    ("Send a message to the client.",
     "recipient email, subject, body",
     "Recipient email address, subject, and message body are all required."),
    ("Remind me about {item}.",
     "reminder_time",
     "A specific date and time are required to set a reminder."),
    ("Translate the document.",
     "text content, source_language, target_language",
     "The document text, source language, and target language are all required."),
    ("Order {qty} of {item}.",
     "vendor or destination system",
     "A target ordering system or vendor identifier is required to place an order."),
]

# ---------------------------------------------------------------------------
# 5.  Filler value pools (for template substitution)
# ---------------------------------------------------------------------------
CITIES      = [
    "Tokyo", "Paris", "New York", "London", "Sydney", "Berlin", "Mumbai",
    "Toronto", "Dubai", "Singapore", "Lagos", "Cairo", "São Paulo", "Seoul",
    "Amsterdam", "Bangkok", "Istanbul", "Mexico City", "Jakarta", "Nairobi",
    "Buenos Aires", "Moscow", "Rome", "Madrid", "Vienna", "Kuala Lumpur",
    "Zurich", "Oslo", "Stockholm", "Warsaw", "Athens", "Prague", "Lisbon",
    "Johannesburg", "Cape Town", "Karachi", "Dhaka", "Manila", "Riyadh",
    "Bogotá", "Lima", "Santiago", "Montreal", "Vancouver", "Chicago",
    "Los Angeles", "San Francisco", "Houston", "Miami", "Seattle",
]
AIRPORTS    = [
    "JFK", "LHR", "CDG", "NRT", "SYD", "BOM", "DXB", "SIN", "LAX", "ORD",
    "FRA", "GRU", "ICN", "AMS", "BKK", "MEX", "EZE", "CGK", "NBO", "JNB",
    "LOS", "CAI", "MXP", "MAD", "VIE", "KUL", "ZRH", "OSL", "ARN", "WAW",
    "ATH", "PRG", "LIS", "MUC", "FCO", "CPH", "BRU", "HEL", "DUB", "LED",
]
DATES       = [
    "2025-01-08", "2025-02-14", "2025-03-15", "2025-03-28", "2025-04-05",
    "2025-04-22", "2025-05-10", "2025-05-19", "2025-06-01", "2025-06-23",
    "2025-07-04", "2025-07-18", "2025-08-11", "2025-08-30", "2025-09-05",
    "2025-09-17", "2025-10-01", "2025-10-12", "2025-10-31", "2025-11-15",
    "2025-11-25", "2025-12-07", "2025-12-20", "2025-12-31",
    "2026-01-10", "2026-02-01", "2026-03-20", "2026-04-15", "2026-05-05",
]
TIMES       = ["07:00", "08:00", "09:00", "09:30", "10:00", "10:30",
               "11:00", "12:00", "13:00", "13:30", "14:00", "14:30",
               "15:00", "15:30", "16:00", "17:00", "18:00", "19:00", "20:00"]
TICKERS     = [
    "AAPL", "GOOGL", "MSFT", "TSLA", "AMZN", "NVDA", "META", "NFLX",
    "AMD", "INTC", "BABA", "TSM", "SONY", "ORCL", "CRM", "ADBE", "PYPL",
    "UBER", "LYFT", "SNAP", "TWTR", "SHOP", "SQ", "COIN", "PLTR",
    "NKE", "DIS", "BA", "GE", "F", "GM", "WMT", "TGT", "COST",
]
QUERIES     = [
    "best Python books 2024", "climate change solutions",
    "how to make sourdough bread", "quantum computing explained",
    "top remote jobs 2025", "electric vehicle pros and cons",
    "machine learning tutorials for beginners", "home workout routines",
    "best noise-cancelling headphones", "healthy meal prep ideas",
    "how to start a podcast", "solar panel installation guide",
    "data science career roadmap", "React vs Vue 2024",
    "best hiking trails in Europe", "how to learn Spanish fast",
    "cryptocurrency regulation news", "AI safety research overview",
    "minimalist home design tips", "passport renewal process",
]
NAMES       = [
    "Alice Johnson", "Bob Smith", "Chen Wei", "Diana Prince", "Ethan Hunt",
    "Fatima Al-Farsi", "George Orwell", "Hana Kobayashi", "Ivan Petrov",
    "Julia Roberts", "Kenji Tanaka", "Lena Müller", "Marco Rossi",
    "Nadia Hassan", "Oscar Wilde", "Priya Sharma", "Qing Liu",
    "Ravi Patel", "Sofia Hernandez", "Tariq Ahmed", "Uma Thurman",
    "Viktor Sokolov", "Wanjiru Kamau", "Xiao Mei", "Yusuf Ibrahim",
    "Zara Khan", "Amara Diallo", "Bruno Ferreira", "Chloe Dupont",
    "David Okonkwo",
]
EMAILS      = [
    "alice@example.com", "bob.smith@corp.io", "diana@hospital.org",
    "ethan@agency.gov", "fatima@startup.ai", "kenji@design.co",
    "lena.m@university.edu", "marco@consulting.it", "nadia@ngo.org",
    "priya@techfirm.in", "ravi@payments.com", "sofia@media.es",
    "tariq@logistics.ae", "viktor@security.ru", "wanjiru@nonprofit.ke",
    "support@example.com", "hr@bigcorp.com", "sales@vendor.net",
    "info@institute.edu", "noreply@service.io",
]
SUBJECTS    = [
    "Meeting Rescheduled", "Project Update", "Invoice #4521",
    "Welcome to the Team", "Action Required", "Quarterly Report",
    "Interview Confirmation", "Partnership Proposal", "Urgent: System Outage",
    "New Policy Announcement", "Event Invitation", "Contract Review",
    "Follow-up: Last Week's Call", "Budget Approval Needed",
    "Security Alert", "Product Launch Update", "Reminder: Deadline Tomorrow",
]
BODIES      = [
    "Please find attached the report.",
    "Looking forward to our call tomorrow.",
    "Kindly review and confirm at your earliest convenience.",
    "The deadline has been moved to next Friday.",
    "Could you please share the latest figures?",
    "We appreciate your continued support.",
    "Please let me know if you have any questions.",
    "I wanted to follow up on our previous conversation.",
    "The meeting has been moved to 3 PM on Thursday.",
    "Your approval is needed before we proceed.",
]
LANGS       = [
    ("English", "Spanish"), ("French", "English"), ("German", "Japanese"),
    ("Arabic", "English"), ("Chinese", "French"), ("Hindi", "English"),
    ("Portuguese", "German"), ("Russian", "English"), ("Korean", "Chinese"),
    ("Italian", "English"), ("Dutch", "French"), ("Turkish", "English"),
    ("Polish", "German"), ("Swedish", "English"), ("Greek", "Italian"),
]
TEXTS_NE    = [
    "Dr. Sarah Connor met with Elon Musk at Tesla HQ on January 5th.",
    "The UN General Assembly convened in New York on September 20.",
    "Apple CEO Tim Cook announced new products at the Cupertino campus.",
    "Amazon's quarterly earnings were released by CFO Brian Olsavsky.",
    "The Olympics will be hosted by Brisbane, Australia in 2032.",
    "Microsoft acquired Activision Blizzard for $68.7 billion in January 2023.",
    "Prime Minister Narendra Modi visited Japan in May 2023.",
    "The World Health Organization declared a public health emergency in Geneva.",
    "SpaceX launched its Starship rocket from Boca Chica, Texas.",
    "Netflix CEO Reed Hastings announced his resignation in January 2023.",
    "The Federal Reserve raised interest rates by 0.25% on March 22.",
    "OpenAI released GPT-4 in San Francisco on March 14, 2023.",
    "Cristiano Ronaldo signed with Al-Nassr FC in Riyadh, Saudi Arabia.",
    "Queen Elizabeth II passed away at Balmoral Castle on September 8, 2022.",
    "The G20 summit was held in New Delhi under India's presidency.",
]
TEXTS_PARSE = [
    ("Alice Johnson", 29, "Berlin"),
    ("Bob Smith", 42, "Toronto"),
    ("Chen Wei", 35, "Shanghai"),
    ("Diana Prince", 31, "London"),
    ("Ethan Hunt", 38, "Vienna"),
    ("Fatima Al-Farsi", 26, "Dubai"),
    ("Kenji Tanaka", 44, "Osaka"),
    ("Lena Müller", 33, "Munich"),
    ("Marco Rossi", 50, "Rome"),
    ("Priya Sharma", 28, "Bangalore"),
    ("Ravi Patel", 37, "Ahmedabad"),
    ("Sofia Hernandez", 41, "Barcelona"),
    ("Tariq Ahmed", 30, "Karachi"),
]
ORDERS = [
    ("ORD-9021", 3, "USB-C cables"), ("ORD-5544", 10, "laptop stands"),
    ("ORD-7731", 2, "mechanical keyboards"), ("ORD-3312", 5, "HDMI adapters"),
    ("ORD-2201", 8, "wireless mice"), ("ORD-6643", 1, "standing desk mat"),
    ("ORD-4499", 4, "monitor arms"), ("ORD-8812", 6, "ethernet cables"),
    ("ORD-1134", 12, "webcam covers"), ("ORD-7705", 3, "phone chargers"),
]
PRODUCTS = [
    ("UltraBook Pro", 1299.99, "Electronics"),
    ("Running Shoes X", 89.95, "Sports"),
    ("Noise-Cancelling Headphones", 349.00, "Audio"),
    ("Standing Desk", 499.00, "Furniture"),
    ("4K Monitor", 599.00, "Electronics"),
    ("Ergonomic Chair", 349.95, "Furniture"),
    ("Protein Powder 2kg", 54.99, "Health"),
    ("Smart Watch Series 9", 429.00, "Wearables"),
    ("Portable SSD 1TB", 109.99, "Storage"),
    ("Coffee Maker Pro", 189.00, "Kitchen"),
]
SENSORS = [
    ("sensor-01", 23.5, "°C", "2025-01-10T08:00:00Z"),
    ("sensor-07", 68.2, "%RH", "2025-01-10T08:05:00Z"),
    ("sensor-12", 1013.0, "hPa", "2025-01-10T08:10:00Z"),
    ("sensor-03", 15.8, "°C", "2025-02-14T12:30:00Z"),
    ("sensor-09", 45.0, "%RH", "2025-03-01T09:00:00Z"),
    ("sensor-15", 998.5, "hPa", "2025-04-05T07:45:00Z"),
    ("sensor-22", 31.2, "°C", "2025-05-20T14:00:00Z"),
]

# Extra pools used exclusively by refusal templates
REFUSAL_DEST    = CITIES + [a + " airport" for a in AIRPORTS[:20]]
REFUSAL_PERSONS = NAMES + ["my manager", "the client", "Dr. Chen", "Prof. Müller",
                            "the team", "HR", "the recruiter", "my colleague"]
REFUSAL_ITEMS   = [
    "the Q3 report", "the outage", "the new feature", "the contract renewal",
    "the product launch", "the security patch", "the budget proposal",
    "the upcoming event", "the pending invoice", "the system migration",
    "the client presentation", "the onboarding", "the annual review",
]
REFUSAL_LANGS   = ["French", "German", "Japanese", "Arabic", "Chinese",
                   "Hindi", "Portuguese", "Russian", "Korean", "Italian"]
REFUSAL_PHRASES = [
    "good morning", "thank you", "where is the nearest exit",
    "I need help", "how much does it cost", "see you tomorrow",
    "please confirm receipt", "best regards",
]
REFUSAL_QTY     = [1, 2, 3, 5, 10, 20, 50, 100]
REFUSAL_CLASSES = ["economy", "business", "first"]

# ---------------------------------------------------------------------------
# 6.  Row generators
# ---------------------------------------------------------------------------

def _msg(user_text: str, assistant_json: dict) -> dict:
    return {
        "messages": [
            {"role": "system",    "content": SYSTEM_PROMPT},
            {"role": "user",      "content": user_text},
            {"role": "assistant", "content": json.dumps(assistant_json, ensure_ascii=False)},
        ]
    }


def _refusal_msg(user_text: str, detail: str) -> dict:
    answer = {"error": "missing_info", "detail": detail}
    return {
        "messages": [
            {"role": "system",    "content": SYSTEM_PROMPT},
            {"role": "user",      "content": user_text},
            {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)},
        ]
    }


def gen_tool_call_row() -> dict:
    idx = random.randrange(len(TOOL_CALL_TEMPLATES))
    tpl = TOOL_CALL_TEMPLATES[idx]
    prompt_tpl, tool_name, ans_fn = tpl[0], tpl[1], tpl[2]

    if tool_name == "get_weather":
        city = random.choice(CITIES)
        return _msg(prompt_tpl.format(city=city), ans_fn(city))

    elif tool_name == "book_flight":
        orig, dest = random.sample(AIRPORTS, 2)
        date = random.choice(DATES)
        ans = ans_fn(orig, dest, date)
        if "business" in prompt_tpl.lower():
            ans["parameters"]["seat_class"] = "business"
        return _msg(prompt_tpl.format(origin=orig, dest=dest, date=date), ans)

    elif tool_name == "search_web":
        q = random.choice(QUERIES)
        return _msg(prompt_tpl.format(query=q), ans_fn(q))

    elif tool_name == "send_email":
        email = random.choice(EMAILS)
        subject = random.choice(SUBJECTS)
        body = random.choice(BODIES)
        return _msg(
            prompt_tpl.format(email=email, subject=subject, body=body),
            ans_fn(email, subject, body),
        )

    elif tool_name == "create_calendar_event":
        title = random.choice(["Team Standup", "Product Review", "Client Call",
                               "1:1 with Manager", "Sprint Planning", "Demo Day"])
        start_dt_obj = datetime.strptime(
            f"{random.choice(DATES)}T{random.choice(TIMES)}:00",
            "%Y-%m-%dT%H:%M:%S",
        )
        end_dt_obj = start_dt_obj + timedelta(hours=1)
        start_dt = start_dt_obj.strftime("%Y-%m-%dT%H:%M:%S")
        end_dt   = end_dt_obj.strftime("%Y-%m-%dT%H:%M:%S")
        loc      = random.choice(CITIES)
        if "{location}" in prompt_tpl:
            return _msg(prompt_tpl.format(title=title, location=loc,
                                          start=start_dt, end=end_dt),
                        ans_fn(title, loc, start_dt, end_dt))
        return _msg(prompt_tpl.format(title=title, start=start_dt, end=end_dt),
                    ans_fn(title, start_dt, end_dt))

    elif tool_name == "get_stock_price":
        ticker = random.choice(TICKERS)
        return _msg(prompt_tpl.format(ticker=ticker), ans_fn(ticker))

    elif tool_name == "translate_text":
        text = random.choice([
            "Good morning", "Thank you very much", "Where is the train station?",
            "I love learning new languages", "The weather is beautiful today",
        ])
        src, tgt = random.choice(LANGS)
        return _msg(prompt_tpl.format(text=text, src=src, tgt=tgt),
                    ans_fn(text, src, tgt))

    elif tool_name == "extract_entity":
        text = random.choice(TEXTS_NE)
        return _msg(prompt_tpl.format(text=text), ans_fn(text))

    # fallback
    return gen_tool_call_row()


def gen_json_extract_row() -> dict:
    idx = random.randrange(len(JSON_EXTRACT_TEMPLATES))
    prompt_tpl, ans_fn = JSON_EXTRACT_TEMPLATES[idx]

    if idx == 0:   # user info
        n, a, c = random.choice(TEXTS_PARSE)
        return _msg(prompt_tpl.format(name=n, age=a, city=c), ans_fn(n, a, c))
    elif idx == 1:  # order
        oid, qty, item = random.choice(ORDERS)
        return _msg(prompt_tpl.format(order_id=oid, qty=qty, item=item),
                    ans_fn(oid, qty, item))
    elif idx == 2:  # product
        name, price, cat = random.choice(PRODUCTS)
        return _msg(prompt_tpl.format(name=name, price=price, cat=cat),
                    ans_fn(name, price, cat))
    elif idx == 3:  # login event
        u = random.choice(NAMES)
        t = f"{random.choice(DATES)}T{random.choice(TIMES)}:00Z"
        ip = f"192.168.{random.randint(0,255)}.{random.randint(1,254)}"
        return _msg(prompt_tpl.format(user=u, time=t, ip=ip), ans_fn(u, t, ip))
    elif idx == 4:  # appointment
        p = random.choice(NAMES)
        d = random.choice(NAMES)
        dt = random.choice(DATES)
        t  = random.choice(TIMES)
        return _msg(prompt_tpl.format(patient=p, doctor=d, date=dt, time=t),
                    ans_fn(p, d, dt, t))
    elif idx == 5:  # invoice
        v = random.choice(["TechCorp", "DesignHub", "CloudNine", "DataWorks"])
        a = round(random.uniform(100, 10000), 2)
        d = random.choice(DATES)
        return _msg(prompt_tpl.format(vendor=v, amount=a, date=d), ans_fn(v, a, d))
    elif idx == 6:  # sensor
        dev, val, unit, ts = random.choice(SENSORS)
        return _msg(prompt_tpl.format(device=dev, val=val, unit=unit, ts=ts),
                    ans_fn(dev, val, unit, ts))

    return gen_json_extract_row()


def gen_refusal_row() -> dict:
    idx = random.randrange(len(REFUSAL_TEMPLATES))
    prompt_tpl, _missing, detail = REFUSAL_TEMPLATES[idx]

    # Build a substitution dict covering every placeholder any template may use
    sub = {
        "dest":    random.choice(REFUSAL_DEST),
        "person":  random.choice(REFUSAL_PERSONS),
        "item":    random.choice(REFUSAL_ITEMS),
        "lang":    random.choice(REFUSAL_LANGS),
        "phrase":  random.choice(REFUSAL_PHRASES),
        "ticker":  random.choice(TICKERS),
        "vendor":  random.choice(["TechCorp", "DesignHub", "CloudNine", "DataWorks",
                                   "NovaSystems", "PrimeTech", "GlobalSupply"]),
        "qty":     random.choice(REFUSAL_QTY),
        "cls":     random.choice(REFUSAL_CLASSES),
    }
    # Fill only the placeholders that exist in this template
    try:
        prompt = prompt_tpl.format(**sub)
    except KeyError:
        prompt = prompt_tpl  # shouldn't happen, but safe fallback
    return _refusal_msg(prompt, detail)


# ---------------------------------------------------------------------------
# 7.  Source: NousResearch/hermes-function-calling-v1 (HF Hub)
#             Fallback: fully synthetic if Hub not available
# ---------------------------------------------------------------------------

def try_load_hf_dataset(n_rows: int) -> list[dict]:
    """
    Pull tool-calling rows from NousResearch/hermes-function-calling-v1.

    Filtering rules (applied per conversation):
      1. Keep only single-turn examples: exactly system / human / gpt (3 turns).
      2. The 'gpt' turn may wrap its JSON inside <tool_call>...</tool_call> tags;
         extract the inner content and validate it parses as a JSON object.
      3. Skip rows where the assistant content is not valid JSON after extraction.

    Returns up to n_rows rows in standard messages format, or [] on failure.
    """
    import re
    _TOOL_CALL_RE = re.compile(
        r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE
    )

    def _extract_assistant_json(raw: str) -> str | None:
        """
        Return the JSON string to store as assistant content, or None to skip.
        Priority:
          1. Content of the first <tool_call>…</tool_call> block.
          2. The raw string itself, if it parses directly as a JSON object.
        """
        m = _TOOL_CALL_RE.search(raw)
        candidate = m.group(1).strip() if m else raw.strip()
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return json.dumps(parsed, ensure_ascii=False)
        except (json.JSONDecodeError, ValueError):
            pass
        return None

    try:
        from datasets import load_dataset
        print("[HF] Downloading NousResearch/hermes-function-calling-v1 …")
        ds = load_dataset(
            "NousResearch/hermes-function-calling-v1",
            split="train",
        )
        print(f"[HF] Dataset loaded — {len(ds):,} rows available.")

        rows, skipped_multi, skipped_json = [], 0, 0
        for ex in ds.shuffle(seed=SEED):
            convs = ex.get("conversations", [])
            # Normalise role names (Hermes uses from/value; OpenAI uses role/content)
            role_map = {"human": "user", "gpt": "assistant",
                        "system": "system", "tool": "tool"}
            msgs = []
            for turn in convs:
                role = role_map.get(
                    turn.get("from", turn.get("role", "")),
                    turn.get("from", turn.get("role", ""))
                )
                content = turn.get("value", turn.get("content", ""))
                msgs.append({"role": role, "content": content})

            # Rule 1: single-turn only — exactly [system, user, assistant]
            if not (len(msgs) == 3
                    and msgs[0]["role"] == "system"
                    and msgs[1]["role"] == "user"
                    and msgs[2]["role"] == "assistant"):
                skipped_multi += 1
                continue

            # Rule 2+3: extract & validate assistant JSON
            clean_asst = _extract_assistant_json(msgs[2]["content"])
            if clean_asst is None:
                skipped_json += 1
                continue

            rows.append({
                "messages": [
                    msgs[0],
                    msgs[1],
                    {"role": "assistant", "content": clean_asst},
                ]
            })
            if len(rows) >= n_rows:
                break

        print(f"[HF] Kept {len(rows):,} rows | "
              f"skipped multi-turn: {skipped_multi} | "
              f"skipped bad JSON: {skipped_json}")
        return rows

    except Exception as exc:
        print(f"[HF] Could not load from Hub ({exc}). Falling back to synthetic data.")
        return []


# ---------------------------------------------------------------------------
# 8.  Build the full dataset
# ---------------------------------------------------------------------------

def row_fingerprint(row: dict) -> str:
    """Return a stable SHA-256 content fingerprint for a dataset row."""
    canonical = json.dumps(row, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def deduplicate(rows: list[dict]) -> list[dict]:
    """Remove duplicate rows (by exact JSON content) before splitting."""
    seen = set()
    out  = []
    for r in rows:
        h = row_fingerprint(r)
        if h not in seen:
            seen.add(h)
            out.append(r)
    removed = len(rows) - len(out)
    if removed:
        print(f"[DEDUP] Removed {removed} duplicate rows ({len(out)} unique remain).")
    return out


def build_dataset() -> list[dict]:
    # Number of real (non-refusal) rows we need
    total_non_refusal = int(TARGET_ROWS * (1 - REFUSAL_FRAC))   # ~2 125
    total_refusal     = TARGET_ROWS - total_non_refusal          # ~375

    # Try to source real data from HF Hub (up to total_non_refusal rows)
    hf_rows   = try_load_hf_dataset(total_non_refusal)
    hf_count  = len(hf_rows)
    need_synth = max(0, total_non_refusal - hf_count)

    print(f"\n[BUILD] HF rows: {hf_count} | Synthetic non-refusal needed: {need_synth}")

    # --- Build non-refusal pool (oversample 8x, deduplicate) ---
    OVERSAMPLE = 8
    non_refusal_pool = hf_rows[:]
    for _ in range(need_synth * OVERSAMPLE):
        if random.random() < 0.6:
            non_refusal_pool.append(gen_tool_call_row())
        else:
            non_refusal_pool.append(gen_json_extract_row())
    random.shuffle(non_refusal_pool)
    non_refusal_pool = deduplicate(non_refusal_pool)
    non_refusal_rows = non_refusal_pool[:total_non_refusal]

    # --- Build refusal pool (oversample 8x, deduplicate) ---
    refusal_pool = []
    for _ in range(total_refusal * OVERSAMPLE):
        refusal_pool.append(gen_refusal_row())
    random.shuffle(refusal_pool)
    refusal_pool = deduplicate(refusal_pool)
    refusal_rows = refusal_pool[:total_refusal]

    actual_refusal = len(refusal_rows)
    actual_non_ref = len(non_refusal_rows)
    print(f"[BUILD] Non-refusal rows (unique): {actual_non_ref}")
    print(f"[BUILD] Refusal rows    (unique): {actual_refusal}")

    all_rows = non_refusal_rows + refusal_rows
    random.shuffle(all_rows)
    print(f"[BUILD] Total rows before split: {len(all_rows):,}")
    return all_rows


# ---------------------------------------------------------------------------
# 9.  Split  (strict non-overlap)
# ---------------------------------------------------------------------------

def split_dataset(rows: list[dict]):
    """Returns (train, val, test) — strictly non-overlapping."""
    n = len(rows)
    train_end = int(n * TRAIN_FRAC)
    val_end   = train_end + int(n * VAL_FRAC)

    train = rows[:train_end]
    val   = rows[train_end:val_end]
    test  = rows[val_end:]

    # Sanity check: no overlapping object IDs or duplicate content fingerprints
    combined = train + val + test
    all_ids = [id(r) for r in combined]
    assert len(all_ids) == len(set(all_ids)), "BUG: overlapping rows detected!"
    all_fps = [row_fingerprint(r) for r in combined]
    assert len(all_fps) == len(set(all_fps)), "BUG: duplicate row content detected across splits!"
    assert len(combined) == n, "BUG: rows lost in split!"

    return train, val, test


# ---------------------------------------------------------------------------
# 10.  Write JSONL
# ---------------------------------------------------------------------------

def write_jsonl(rows: list[dict], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"  → {path.relative_to(REPO_ROOT)}  ({len(rows):,} rows)")


# ---------------------------------------------------------------------------
# 11.  Validation helpers
# ---------------------------------------------------------------------------

def _validate_row(row: dict, idx: int) -> list[str]:
    errors = []
    msgs = row.get("messages", [])
    if not isinstance(msgs, list) or len(msgs) < 3:
        errors.append(f"Row {idx}: messages must have >= 3 turns")
        return errors
    for t in msgs:
        if "role" not in t or "content" not in t:
            errors.append(f"Row {idx}: missing role/content in turn {t}")
    # Assistant content must be valid JSON
    asst = msgs[-1]["content"]
    try:
        parsed = json.loads(asst)
        if not isinstance(parsed, dict):
            errors.append(f"Row {idx}: assistant JSON is not an object")
    except json.JSONDecodeError as e:
        errors.append(f"Row {idx}: invalid assistant JSON — {e}")
    return errors


def find_split_duplicates(
    train: list[dict], val: list[dict], test: list[dict]
) -> list[str]:
    """Detect within-split and cross-split duplicate rows via content fingerprints."""
    errors = []
    seen: dict[str, str] = {}
    for split_name, rows in [("train", train), ("val", val), ("test", test)]:
        for i, row in enumerate(rows):
            fp = row_fingerprint(row)
            if fp in seen:
                errors.append(
                    f"{split_name}/Row {i}: duplicate content (already in {seen[fp]})"
                )
            else:
                seen[fp] = f"{split_name}[{i}]"
    return errors


def validate_splits(train, val, test) -> None:
    print("\n[VALIDATE] Checking all rows …")
    all_errors = []
    for split_name, rows in [("train", train), ("val", val), ("test", test)]:
        for i, row in enumerate(rows):
            errs = _validate_row(row, i)
            if errs:
                all_errors.extend([f"{split_name}/{e}" for e in errs])

    all_errors.extend(find_split_duplicates(train, val, test))

    if all_errors:
        print(f"[VALIDATE] ⚠  {len(all_errors)} errors found:")
        for e in all_errors[:20]:
            print(f"  {e}")
        sys.exit(1)
    else:
        print("[VALIDATE] ✓ All rows pass schema and uniqueness checks.")


# ---------------------------------------------------------------------------
# 12.  Stats
# ---------------------------------------------------------------------------

def print_stats(train, val, test) -> None:
    total = len(train) + len(val) + len(test)
    def refusal_count(rows):
        return sum(1 for r in rows
                   if '"error": "missing_info"' in r["messages"][-1]["content"]
                   or '"error":"missing_info"' in r["messages"][-1]["content"])

    print("\n" + "=" * 55)
    print(f"{'Split':<10} {'Rows':>8}  {'Refusals':>10}  {'Refusal%':>9}")
    print("-" * 55)
    for name, rows in [("train", train), ("val", val), ("test", test)]:
        rc = refusal_count(rows)
        pct = rc / len(rows) * 100 if rows else 0
        print(f"{name:<10} {len(rows):>8,}  {rc:>10,}  {pct:>8.1f}%")
    print("-" * 55)
    print(f"{'TOTAL':<10} {total:>8,}")
    print("=" * 55)


# ---------------------------------------------------------------------------
# 13.  Entry point
# ---------------------------------------------------------------------------

def main():
    print("=" * 55)
    print("  SLM Fine-tune — Data Preparation")
    print("=" * 55)

    all_rows = build_dataset()
    train, val, test = split_dataset(all_rows)
    validate_splits(train, val, test)

    print("\n[WRITE] Saving splits …")
    write_jsonl(train, OUT_DIR / "train.jsonl")
    write_jsonl(val,   OUT_DIR / "val.jsonl")
    write_jsonl(test,  OUT_DIR / "test.jsonl")

    print_stats(train, val, test)
    print("\n✓ Done. Files written to data/processed/\n")


if __name__ == "__main__":
    main()
