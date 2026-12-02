import argparse
import json
import logging
import re
import sys
import time

from openai import OpenAI

import config

log = logging.getLogger("route_intent")

SAMPLE_QUERIES = {
    "A": "I need 5 lakhs urgently for a medical emergency. CIBIL score is around 760, salary 60k.",
    "B": "Looking for a lifetime free credit card with lounge access. Don't want any personal loan.",
    "C": "How can I check my credit score for free without affecting it?",
}

PRODUCTS = ["PERSONAL_LOAN", "CREDIT_CARD", "CREDIT_SCORE", "OTHER"]
URGENCY = ["HIGH", "MEDIUM", "LOW"]

KEY_MAP = {
    "product": "primary_product",
    "amount": "requested_amount",
    "cibil": "credit_score_mentioned",
    "income": "monthly_income_mentioned",
    "urgency": "urgency_level",
}

FALLBACK = {
    "primary_product": "OTHER",
    "requested_amount": None,
    "credit_score_mentioned": None,
    "monthly_income_mentioned": None,
    "urgency_level": "MEDIUM",
}

SYSTEM_PROMPT = (
    "Classify a Paisabazaar user query and extract its details.\n"
    "product = what the user wants. A product the user says they don't want is never the product.\n"
    "CREDIT_SCORE = check/improve score or report. OTHER = anything else.\n"
    "amount = loan/limit asked, income = monthly income (annual/12), cibil = credit score.\n"
    "Amounts are full rupee integers, keep numbers as written (60000 stays 60000, five lakh = 500000).\n"
    "urgency: HIGH = urgent/emergency/need now, MEDIUM = wants to apply, LOW = just asking for info.\n"
    "null if not mentioned."
)

ROUTE_SCHEMA = {
    "type": "object",
    "properties": {
        "product": {"type": "string", "enum": PRODUCTS},
        "amount": {"type": ["integer", "null"]},
        "cibil": {"type": ["integer", "null"]},
        "income": {"type": ["integer", "null"]},
        "urgency": {"type": "string", "enum": URGENCY},
    },
    "required": list(KEY_MAP),
    "additionalProperties": False,
}

ROUTE_TOOL = {
    "type": "function",
    "function": {
        "name": "route_query",
        "strict": True,
        "parameters": ROUTE_SCHEMA,
    },
}

UNITS = {
    "k": 1_000,
    "thousand": 1_000,
    "l": 100_000,
    "lac": 100_000,
    "lakh": 100_000,
    "cr": 10_000_000,
    "crore": 10_000_000,
}

AMOUNT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(k|thousand|lakhs?|lacs?|l|crores?|cr)\b", re.IGNORECASE)
NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")

PRODUCT_TERMS = {
    "PERSONAL_LOAN": r"(?:personal\s+)?loans?",
    "CREDIT_CARD": r"credit\s*cards?",
    "CREDIT_SCORE": r"(?:credit|cibil)\s+(?:score|report)",
}

NEGATION = (
    r"\b(?:don[’']?t|do\s+not|not|no|never)\b"
    r"(?:\s+(?:want|need|looking|interested|for|any|a|an|in|to|take|get|apply))*\s+"
)

PRODUCT_RE = {p: re.compile(t, re.IGNORECASE) for p, t in PRODUCT_TERMS.items()}
NEGATED_RE = {p: re.compile(NEGATION + t, re.IGNORECASE) for p, t in PRODUCT_TERMS.items()}


def normalize_amounts(text):
    text = re.sub(r"(?<=\d),(?=\d)", "", text)

    def expand(m):
        unit = m.group(2).lower().rstrip("s")
        return str(round(float(m.group(1)) * UNITS[unit]))

    return AMOUNT_RE.sub(expand, text)


def to_int(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def match_scale(value, numbers):
    if value is None or value in numbers:
        return value
    for mult in (1_000, 100_000, 10_000_000):
        if value * mult in numbers:
            return value * mult
    return value


def clean_output(data, text):
    out = {full: data.get(short) for short, full in KEY_MAP.items()}

    if out["primary_product"] not in PRODUCTS:
        out["primary_product"] = "OTHER"
    if out["urgency_level"] not in URGENCY:
        out["urgency_level"] = "MEDIUM"

    numbers = {round(float(n)) for n in NUMBER_RE.findall(text)}

    for key in ("requested_amount", "credit_score_mentioned", "monthly_income_mentioned"):
        value = to_int(out[key])
        out[key] = value if value and value > 0 else None

    for key in ("requested_amount", "monthly_income_mentioned"):
        out[key] = match_scale(out[key], numbers)

    score = out["credit_score_mentioned"]
    if score is not None and not 300 <= score <= 900:
        out["credit_score_mentioned"] = None

    return out


def fix_negation(query, result):
    rejected = {p for p, rx in NEGATED_RE.items() if rx.search(query)}
    if result["primary_product"] not in rejected:
        return result

    wanted = [p for p, rx in PRODUCT_RE.items() if p not in rejected and rx.search(query)]
    new_product = wanted[0] if wanted else "OTHER"
    log.info("model picked %s which the user rejected, switching to %s", result["primary_product"], new_product)
    result["primary_product"] = new_product
    return result


def build_request(text):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": text},
    ]

    if config.PROVIDER == "ollama":
        params = {
            "model": config.MODEL,
            "messages": messages,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "route_query", "strict": True, "schema": ROUTE_SCHEMA},
            },
            "max_tokens": config.MAX_TOKENS,
            "temperature": 0,
        }
    else:
        params = {
            "model": config.MODEL,
            "messages": messages,
            "tools": [ROUTE_TOOL],
            "tool_choice": {"type": "function", "function": {"name": "route_query"}},
            "parallel_tool_calls": False,
            "max_completion_tokens": config.MAX_TOKENS,
        }

    if config.REASONING_EFFORT:
        params["reasoning_effort"] = config.REASONING_EFFORT
    return params


def route(client, query):
    text = normalize_amounts(query)
    params = build_request(text)

    start = time.perf_counter()
    try:
        resp = client.chat.completions.create(**params)
    except Exception as e:
        latency = (time.perf_counter() - start) * 1000
        log.error("llm call failed after %.0f ms: %s", latency, e)
        return dict(FALLBACK), latency, None
    latency = (time.perf_counter() - start) * 1000

    msg = resp.choices[0].message
    raw = msg.tool_calls[0].function.arguments if msg.tool_calls else msg.content

    try:
        data = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        log.warning("could not parse model output %r, using fallback", raw)
        return dict(FALLBACK), latency, resp.usage

    result = fix_negation(query, clean_output(data, text))
    return result, latency, resp.usage


def warm_up(client):
    start = time.perf_counter()
    try:
        if config.PROVIDER == "ollama":
            client.with_options(timeout=120).chat.completions.create(**build_request("hi"))
        else:
            client.models.retrieve(config.MODEL)
        log.info("warm up done in %.0f ms", (time.perf_counter() - start) * 1000)
    except Exception as e:
        log.warning("warm up failed: %s", e)


def setup_logging():
    config.LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")

    log.setLevel(logging.INFO)
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(config.LOG_FILE, encoding="utf-8")):
        handler.setFormatter(fmt)
        log.addHandler(handler)


def main():
    parser = argparse.ArgumentParser(description="Paisabazaar intent router")
    parser.add_argument("queries", nargs="*", help="queries to route (runs sample queries A, B, C if none given)")
    parser.add_argument("--no-warmup", action="store_true", help="skip the warm up call")
    args = parser.parse_args()

    setup_logging()

    if config.PROVIDER == "openai" and (not config.API_KEY or config.API_KEY.startswith("sk-your")):
        log.error("OPENAI_API_KEY is not set, add your key in .env or use LLM_PROVIDER=ollama")
        sys.exit(1)

    client = OpenAI(
        api_key=config.API_KEY,
        base_url=config.BASE_URL,
        timeout=config.REQUEST_TIMEOUT,
        max_retries=1,
    )

    if args.queries:
        queries = {str(i): q for i, q in enumerate(args.queries, start=1)}
    else:
        queries = SAMPLE_QUERIES

    log.info(
        "provider=%s model=%s reasoning_effort=%s target=%d ms",
        config.PROVIDER,
        config.MODEL,
        config.REASONING_EFFORT or "-",
        config.LATENCY_TARGET_MS,
    )

    if not args.no_warmup:
        warm_up(client)

    latencies = []
    total_in = total_out = 0

    for qid, query in queries.items():
        result, latency, usage = route(client, query)
        latencies.append(latency)

        tokens_in = usage.prompt_tokens if usage else 0
        tokens_out = usage.completion_tokens if usage else 0
        total_in += tokens_in
        total_out += tokens_out

        status = "OK" if latency <= config.LATENCY_TARGET_MS else "SLOW"
        log.info("query %s | %s", qid, query)
        log.info("query %s | latency %.0f ms [%s] | tokens in=%d out=%d", qid, latency, status, tokens_in, tokens_out)
        log.info("query %s | %s", qid, json.dumps(result))

    under = sum(1 for x in latencies if x <= config.LATENCY_TARGET_MS)
    log.info(
        "summary | %d queries | avg %.0f ms | max %.0f ms | %d/%d under %d ms | tokens in=%d out=%d",
        len(latencies),
        sum(latencies) / len(latencies),
        max(latencies),
        under,
        len(latencies),
        config.LATENCY_TARGET_MS,
        total_in,
        total_out,
    )


if __name__ == "__main__":
    main()
