import os
import re
import threading
import time
from collections import OrderedDict

import pandas as pd

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from rag import retrieve_context

load_dotenv()


# ---------- Model Configuration ----------

DEFAULT_MODELS = [
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
]

# Override without code changes: GEMINI_MODELS="model-a,model-b"
MODELS = [
    m.strip()
    for m in os.getenv("GEMINI_MODELS", ",".join(DEFAULT_MODELS)).split(",")
    if m.strip()
]

MAX_TOOL_ROUNDS = 5
MAX_TOTAL_TOOL_CALLS = 5

# Speed limits: a stalled connection must fail fast instead of hanging.
def _env_number(name, default):
    """Read a positive number from the environment, else use the default."""
    try:
        value = float(os.getenv(name, ""))
        return value if value > 0 else default
    except ValueError:
        return default


# Google enforces the request timeout as a server-side deadline (the SDK
# sends it as X-Server-Timeout), so a slow model returns 504 DEADLINE_EXCEEDED
# when it needs longer. Override with GEMINI_TIMEOUT_SECONDS and
# GEMINI_TOTAL_BUDGET_SECONDS if Gemini is slow.
REQUEST_TIMEOUT_MS = int(_env_number("GEMINI_TIMEOUT_SECONDS", 30) * 1000)
TOTAL_TIME_BUDGET_SECONDS = _env_number("GEMINI_TOTAL_BUDGET_SECONDS", 75)
MIN_ATTEMPT_SECONDS = 10           # don't start a request with less time left
RETRIEVAL_TIMEOUT_SECONDS = 10     # knowledge-base lookup

# Temporary server-side problems (503 "high demand", 504 and friends).
RETRY_CODES = {500, 502, 503, 504}
MAX_RETRIES = 0            # retrying a busy model rarely helps: switch models
BACKOFF_SECONDS = 1.5

# Model switching: try the next model straight away, and remember which
# models are struggling so later questions don't waste time on them.
MODEL_PASSES = 2                      # tries each model up to twice
PASS_PAUSE_SECONDS = 0
MODEL_COOLDOWN_SECONDS = {"busy": 60, "quota": 600}

# Answer cache: identical question on identical data costs zero API requests.
CACHE_TTL_SECONDS = 60 * 60
CACHE_MAX_ENTRIES = 100


def make_client(api_key):
    """Gemini client whose requests time out instead of hanging forever.

    GEMINI_BASE_URL (optional) points the client at a proxy or a test server.
    """
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=REQUEST_TIMEOUT_MS,
            base_url=os.getenv("GEMINI_BASE_URL") or None,
        ),
    )


def thinking_config():
    """Optional speed-up: limit the model's "thinking" time.

    Off by default. Set GEMINI_THINKING_BUDGET=0 (token budget) or
    GEMINI_THINKING_LEVEL=low (newer models) in .env to try it. Returns
    None when unset or invalid.
    """
    budget = os.getenv("GEMINI_THINKING_BUDGET", "").strip()
    level = os.getenv("GEMINI_THINKING_LEVEL", "").strip()
    try:
        if budget:
            return types.ThinkingConfig(thinking_budget=int(budget))
        allowed = {
            item.name for item in types.ThinkingLevel
            if "UNSPECIFIED" not in item.name
        }
        if level and level.upper() in allowed:
            return types.ThinkingConfig(thinking_level=level.upper())
    except Exception:
        return None
    return None


_GUIDANCE_BLOCK = re.compile(
    r"Source title: (?P<title>[^\n]*)\nSource URL: (?P<url>[^\n]*)\n"
    r"Similarity distance: [^\n]*\nRetrieved passage:\n(?P<passage>.*?)"
    r"(?=\n\nSource title: |\Z)", re.S)


def format_guidance(context, max_passages=3, max_chars=500):
    """Turn retrieved knowledge-base text into readable markdown, or None."""
    blocks = []
    for match in _GUIDANCE_BLOCK.finditer(context or ""):
        passage = " ".join(match.group("passage").split())
        if len(passage) > max_chars:
            passage = passage[:max_chars].rsplit(" ", 1)[0] + "…"
        blocks.append(
            f"**{match.group('title').strip()}** "
            f"([source]({match.group('url').strip()}))\n> {passage}"
        )
        if len(blocks) >= max_passages:
            break
    return "\n\n".join(blocks) if blocks else None


# ---------- Model health memory ----------

_model_unavailable_until = {}
_last_good_model = None


def reset_model_health():
    global _last_good_model
    _model_unavailable_until.clear()
    _last_good_model = None


def _ordered_models():
    """Models to try: the last one that worked, other healthy ones, then
    any that recently failed (still tried last, never skipped entirely)."""
    now = time.monotonic()
    healthy = [m for m in MODELS if _model_unavailable_until.get(m, 0) <= now]
    resting = [m for m in MODELS if m not in healthy]
    if _last_good_model in healthy:
        healthy.remove(_last_good_model)
        healthy.insert(0, _last_good_model)
    return healthy + resting


def _mark_model(model, kind):
    cooldown = MODEL_COOLDOWN_SECONDS.get(kind)
    if cooldown:
        _model_unavailable_until[model] = time.monotonic() + cooldown


def _mark_model_ok(model):
    global _last_good_model
    _model_unavailable_until.pop(model, None)
    _last_good_model = model


def _model_rounds(deadline, skip):
    """Yield models to try, across up to MODEL_PASSES passes.

    Stops when the time budget is nearly gone. Models in `skip` (daily
    quota used up) are not tried again.
    """
    for pass_number in range(MODEL_PASSES):
        if pass_number:
            time.sleep(PASS_PAUSE_SECONDS)
        for model in _ordered_models():
            if model in skip:
                continue
            if deadline - time.monotonic() < MIN_ATTEMPT_SECONDS:
                return
            yield model


def _note_budget_exhausted(deadline, failures, kinds):
    if deadline - time.monotonic() < MIN_ATTEMPT_SECONDS:
        failures.append("time budget for this question is used up")
        if not kinds or kinds[-1] != "busy":
            kinds.append("busy")


# ---------- Errors ----------

class AIUnavailableError(RuntimeError):
    """Raised when no Gemini model could answer.

    user_message  : short, safe text to show in the UI
    kind          : "quota" | "busy" | "config" | "other"
    details       : raw per-model errors, for logs only (never show to users)
    fallback_text : retrieved guidance passages, if any, to show instead
    """

    def __init__(self, user_message, kind="other", details=None,
                 fallback_text=None):
        super().__init__(user_message)
        self.user_message = user_message
        self.kind = kind
        self.details = details or []
        # Knowledge-base passages retrieved before the AI failed (no AI used)
        self.fallback_text = fallback_text


_NETWORK_ERROR_NAMES = {
    "TimeoutError", "ConnectionError",            # built-ins
    "TimeoutException", "TransportError",         # httpx-style libraries
}


def _is_network_error(error):
    """Timeouts and connection failures, whichever HTTP library raised them.

    Matches by class name because the Gemini SDK may use httpx or its own
    bundled copy (httpx2), and the exception classes differ between them.
    """
    return any(k.__name__ in _NETWORK_ERROR_NAMES for k in type(error).__mro__)


def _classify_error(error):
    """Map an exception to: quota, busy, config or other."""
    if isinstance(error, genai_errors.APIError):
        code = getattr(error, "code", None)
        if code == 429:
            return "quota"
        if code in RETRY_CODES:
            return "busy"
        if code in (401, 403):
            return "config"
        return "other"

    if _is_network_error(error):
        return "busy"

    return "other"


def _friendly_message(kinds):
    """Pick one user-facing message from the failures seen across models."""
    if "config" in kinds:
        return (
            "The AI assistant isn't configured correctly (API key problem). "
            "The dashboard still works."
        )
    if kinds and all(k == "quota" for k in kinds):
        return (
            "The AI assistant has reached its free daily limit. "
            "Please try again later. The dashboard and quick answers "
            "still work."
        )
    if "busy" in kinds:
        return (
            "The AI service is busy right now. Please try again in a "
            "minute. The dashboard and quick answers still work."
        )
    return (
        "The AI assistant couldn't answer that right now. "
        "Please try again shortly."
    )


# ---------- Analytics Functions ----------

def category_spending(df, category):
    expenses = df[
        df["Debit/Credit"].astype(str).str.strip().str.lower()
        == "debit"
    ]

    result = expenses[
        expenses["Category"].astype(str).str.strip().str.lower()
        == category.strip().lower()
    ]

    return {
        "category": category,
        "total_spending": round(float(result["Amount"].sum()), 2),
        "transaction_count": int(len(result))
    }


def compare_months(df, month1, month2):
    expenses = df[
        df["Debit/Credit"].astype(str).str.strip().str.lower()
        == "debit"
    ].copy()

    expenses["Date"] = pd.to_datetime(
        expenses["Date"], errors="coerce"
    )

    expenses["Month"] = expenses["Date"].dt.strftime("%Y-%m")

    total1 = expenses.loc[
        expenses["Month"] == month1, "Amount"
    ].sum()

    total2 = expenses.loc[
        expenses["Month"] == month2, "Amount"
    ].sum()

    return {
        month1: round(float(total1), 2),
        month2: round(float(total2), 2),
        "difference": round(float(total2 - total1), 2)
    }


def top_categories(df):
    expenses = df[
        df["Debit/Credit"].astype(str).str.strip().str.lower()
        == "debit"
    ]

    totals = expenses.groupby("Category")["Amount"].sum()

    return {
        str(category): round(float(amount), 2)
        for category, amount in
        totals.sort_values(ascending=False).head(5).items()
    }


def merchant_spending(df, keyword):
    """Total expenses whose description contains a keyword (merchant search).

    Plain-text, case-insensitive match (not a regex), so "swiggy" finds
    "SWIGGY ORDER 123".
    """
    keyword = str(keyword).strip()

    expenses = df[
        df["Debit/Credit"].astype(str).str.strip().str.lower()
        == "debit"
    ]

    if not keyword:
        matches = expenses.iloc[0:0]
    else:
        matches = expenses[
            expenses["Details"].astype(str).str.contains(
                keyword, case=False, regex=False, na=False
            )
        ]

    return {
        "keyword": keyword,
        "total_spending": round(float(matches["Amount"].sum()), 2),
        "transaction_count": int(len(matches))
    }


def search_transactions(df, keyword):
    """Public name for the merchant search: total expenses whose
    description contains `keyword` (case-insensitive, credits ignored)."""
    return merchant_spending(df, keyword)


def spending_by_category(df):
    """Total expenses for every category (used by quick answers)."""
    expenses = df[
        df["Debit/Credit"].astype(str).str.strip().str.lower()
        == "debit"
    ]

    totals = expenses.groupby("Category")["Amount"].sum()

    return {
        str(category): round(float(amount), 2)
        for category, amount in
        totals.sort_values(ascending=False).items()
    }


# ---------- Quick answers (no LLM, no quota, always exact) ----------

QUICK_QUESTIONS = {
    "spending_by_category": "Spending by category",
    "top_categories": "Top 5 categories",
    "latest_two_months": "Compare latest two months",
}


def _money(x):
    return f"₹{x:,.0f}"


def quick_answer(df, key):
    """Answer common questions straight from pandas. Returns markdown."""

    if key == "spending_by_category":
        data = spending_by_category(df)
        if not data:
            return "No expenses found."
        lines = [f"- **{name}**: {_money(total)}" for name, total in data.items()]
        return "Here is your spending in each category:\n\n" + "\n".join(lines)

    if key == "top_categories":
        data = top_categories(df)
        if not data:
            return "No expenses found."
        lines = [
            f"{i}. **{name}**: {_money(total)}"
            for i, (name, total) in enumerate(data.items(), start=1)
        ]
        return "Your top spending categories:\n\n" + "\n".join(lines)

    if key == "latest_two_months":
        months = sorted(
            pd.to_datetime(df["Date"], errors="coerce")
            .dropna().dt.strftime("%Y-%m").unique().tolist()
        )
        if len(months) < 2:
            return "At least two months of data are needed for a comparison."
        m1, m2 = months[-2], months[-1]
        data = compare_months(df, m1, m2)
        diff = data["difference"]
        direction = "more" if diff > 0 else "less"
        return (
            f"**{m1}**: {_money(data[m1])}\n\n"
            f"**{m2}**: {_money(data[m2])}\n\n"
            f"You spent {_money(abs(diff))} {direction} in {m2} than in {m1}."
        )

    raise ValueError(f"Unknown quick question: {key}")


# ---------- Answer cache ----------

_CACHE = OrderedDict()


def _data_fingerprint(df):
    """Cheap hash of the numbers the answer depends on."""
    columns = [c for c in ["Date", "Details", "Amount", "Debit/Credit", "Category"]
               if c in df.columns]
    row_hashes = pd.util.hash_pandas_object(df[columns], index=False)
    return f"{len(df)}:{int(row_hashes.sum())}"


def _cache_key(df, question):
    normalized = " ".join(question.lower().split())
    return (_data_fingerprint(df), normalized)


def _cache_get(key):
    entry = _CACHE.get(key)
    if entry is None:
        return None
    saved_at, result = entry
    if time.time() - saved_at > CACHE_TTL_SECONDS:
        del _CACHE[key]
        return None
    _CACHE.move_to_end(key)
    return result


def _cache_put(key, result):
    _CACHE[key] = (time.time(), result)
    _CACHE.move_to_end(key)
    while len(_CACHE) > CACHE_MAX_ENTRIES:
        _CACHE.popitem(last=False)


def clear_cache():
    _CACHE.clear()


# ---------- Gemini call with retry ----------

def _generate_with_retry(client, model, history, config, deadline=None):
    """One generate_content call. Retries only temporary server errors.

    Raises TimeoutError (treated as "busy") once the time budget is used up.
    """
    for attempt in range(MAX_RETRIES + 1):
        if (
            deadline is not None
            and deadline - time.monotonic() < MIN_ATTEMPT_SECONDS
        ):
            raise TimeoutError("time budget for this question is used up")
        # Never let one request run past the question's time budget.
        call_config = config
        if deadline is not None:
            seconds = min(REQUEST_TIMEOUT_MS / 1000, deadline - time.monotonic())
            call_config = config.model_copy(update={
                "http_options": types.HttpOptions(
                    timeout=max(int(seconds * 1000), 1000)
                )
            })
        try:
            return client.models.generate_content(
                model=model,
                contents=history,
                config=call_config
            )
        except Exception as error:
            if (
                _classify_error(error) == "busy"
                and attempt < MAX_RETRIES
            ):
                time.sleep(BACKOFF_SECONDS * (2 ** attempt))
                continue
            raise


# ---------- Shared helper for other modules ----------

def generate_with_fallback(client, contents, config):
    """One Gemini request: retries temporary errors, then tries each model.

    Returns the first response. Raises AIUnavailableError (UI-safe message,
    raw errors in .details) if every model fails.
    """
    failures = []
    kinds = []
    skip = set()
    deadline = time.monotonic() + TOTAL_TIME_BUDGET_SECONDS

    for model in _model_rounds(deadline, skip):
        try:
            response = _generate_with_retry(
                client, model, contents, config, deadline
            )
            _mark_model_ok(model)
            return response
        except Exception as error:
            kind = _classify_error(error)
            failures.append(f"{model}: [{kind}] {error}")
            kinds.append(kind)
            _mark_model(model, kind)
            if kind == "quota":
                skip.add(model)
            if kind == "config":
                break

    _note_budget_exhausted(deadline, failures, kinds)

    raise AIUnavailableError(
        _friendly_message(kinds),
        kind=kinds[-1] if kinds else "other",
        details=failures,
    )


# ---------- Speed: skip unneeded steps ----------

def _retrieve_with_timeout(question, seconds=None):
    """Knowledge lookup that cannot stall the answer.

    Runs in a background thread so a slow embedding call or a locked
    database file can't hang the whole question.
    """
    seconds = RETRIEVAL_TIMEOUT_SECONDS if seconds is None else seconds
    box = {}

    def work():
        try:
            box["value"] = retrieve_context(question)
        except Exception as error:
            box["error"] = error

    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    worker.join(seconds)

    if worker.is_alive():
        raise TimeoutError("knowledge lookup timed out")
    if "error" in box:
        raise box["error"]
    return box["value"]



_GUIDANCE_WORDS = re.compile(
    r"\b(should|advice|tips?|explain|what is|what are|why|rule|reasonable|"
    r"good|bad|improve|reduce|cut|save|saving|savings|budget(?:ing)?|"
    r"emergency|invest\w*|debt|goal|plan|recommend\w*)\b", re.I)

_DATA_WORDS = re.compile(
    r"\b(how much|how many|total|spent|spend|spending|compare|top|highest|"
    r"biggest|categories|category|month|transactions?)\b", re.I)


def needs_knowledge(question):
    """True if the knowledge base could help answer this question.

    Questions that only ask about the user's own numbers skip the lookup.
    """
    return bool(_GUIDANCE_WORDS.search(question)) or not _DATA_WORDS.search(question)


_DIRECT_QUESTION = re.compile(
    r"^\s*(?:"
    # "how much did I spend on X", "how much i spent on X", "how much spent on X"
    r"how much (?:money )?(?:(?:did|have|do) )?(?:i )?(?:spend|spent) "
    r"(?:on|at|for)\s+(?P<what1>[^?.!]+)"
    r"|what(?:'s| is) my total "
    r"(?P<what2>[^?.!]+?)\s+spending"
    # "what is my total spending on X", "total spent on X", "total expenses for X"
    r"|(?:what(?:'s| is) )?(?:my )?total (?:spending|spend|spent|expenses?) "
    r"(?:on|at|for)\s+(?P<what3>[^?.!]+)"
    # "spent on X", "i spent on X", "my spending on X"
    r"|(?:i |my )?(?:spent|spending) (?:on|at|for)\s+(?P<what4>[^?.!]+)"
    r")\s*[?.!]*\s*$",
    re.I
)


def _rupees(value):
    return f"₹{value:,.2f}"


# Category overviews: only when the question has no extra conditions that
# the shortcut would silently ignore (a month, a merchant, a comparison...).
_OVERVIEW_QUALIFIERS = re.compile(
    r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\b"
    r"|\b\d{4}\b"
    r"|\b(last|this|previous|past|during|since|between|week|year|today|"
    r"yesterday|merchant|store|shop|vendor|compare|versus|vs|monthly|"
    r"per month|each month|every month)\b", re.I)

_TOP_CATEGORIES_Q = re.compile(
    r"\b(top|highest|biggest|largest|most)\b[\w\s]*\bcategor(?:y|ies)\b"
    r"|\bcategor(?:y|ies)\b[\w\s]*\b(?:most|highest)\b", re.I)

_EACH_CATEGORY_Q = re.compile(
    r"\b(?:each|every|all)\b[\w\s]*\bcategor(?:y|ies)\b"
    r"|\bbreakdown\b[\w\s]*\bcategor"
    r"|\bcategor(?:y|ies)\b[\w\s]*\bbreakdown\b"
    r"|\bspending by categor", re.I)

_COMPARE_LATEST_Q = re.compile(
    r"^\s*compare (?:my )?(?:monthly )?(?:expenses|spending)"
    r"(?: (?:in|for|over))?(?: the)?"
    r"(?: (?:latest|last|most recent|recent) two months)?\s*[?.!]*\s*$"
    r"|^\s*compare (?:my )?monthly (?:expenses|spending)\s*[?.!]*\s*$", re.I)


def _overview_answer(df, question):
    """Top categories, spending by category, or the latest-two-months
    comparison. Returns a result dict or None."""
    key = None

    if _COMPARE_LATEST_Q.match(question) and re.search(r"\bmonth", question, re.I):
        key = "latest_two_months"
    elif not _OVERVIEW_QUALIFIERS.search(question):
        if _TOP_CATEGORIES_Q.search(question):
            key = "top_categories"
        elif _EACH_CATEGORY_Q.search(question):
            key = "spending_by_category"

    if key is None:
        return None

    if key == "latest_two_months":
        months = sorted(
            pd.to_datetime(df["Date"], errors="coerce")
            .dropna().dt.strftime("%Y-%m").unique().tolist()
        )
        if len(months) < 2:
            return None
        tool, arguments = "get_month_comparison", {
            "month1": months[-2], "month2": months[-1]}
        result = compare_months(df, months[-2], months[-1])
    elif key == "top_categories":
        tool, arguments, result = "get_top_categories", {}, top_categories(df)
    else:
        tool, arguments, result = (
            "spending_by_category", {}, spending_by_category(df))

    if not result:
        return None

    return {
        "response": quick_answer(df, key),
        "model": "direct (no AI call)",
        "tool_calls": [{
            "tool_name": tool,
            "arguments": arguments,
            "success": True,
            "result": result,
        }],
        "knowledge_used": False,
        "direct": True,
        "cached": False,
    }


def answer_directly(df, question):
    """Answer simple spending and overview questions without Gemini."""

    # Handle supported overview questions first.
    overview = _overview_answer(df, question)
    if overview is not None:
        return overview

    match = _DIRECT_QUESTION.match(question)

    if not match:
        return None

    what = next(
        (value for value in match.groups() if value),
        ""
    )
    what = " ".join(what.split()).strip()

    if not (2 <= len(what) <= 40):
        return None

    categories = {
        str(c).strip().lower(): str(c).strip()
        for c in df["Category"].dropna().unique()
        if str(c).strip().lower() != "uncategorized"
    }

    if what.lower() in categories:
        name = categories[what.lower()]
        result = category_spending(df, name)

        if result["transaction_count"] == 0:
            return None

        return {
            "response": (
                f"You spent **{_rupees(result['total_spending'])}** across "
                f"**{result['transaction_count']} transactions** in "
                f"**{name}**."
            ),
            "model": "direct (no AI call)",
            "tool_calls": [{
                "tool_name": "get_category_spending",
                "arguments": {"category": name},
                "success": True,
                "result": result
            }],
            "knowledge_used": False,
            "direct": True,
            "cached": False,
        }

    if any(what.lower() in category for category in categories):
        # Ambiguous partial category (for example "food" vs "Food delivery"):
        # let Gemini interpret the question.
        return None

    # Otherwise search transaction descriptions
    result = merchant_spending(df, what)

    if result["transaction_count"] == 0:
        return None

    return {
        "response": (
            f"You spent **{_rupees(result['total_spending'])}** "
            f"across **{result['transaction_count']} transactions** "
            f"matching **{what}**."
        ),
        "model": "direct (no AI call)",
        "tool_calls": [{
            "tool_name": "search_transactions",
            "arguments": {"keyword": what},
            "success": True,
            "result": result
        }],
        "knowledge_used": False,
        "direct": True,
        "cached": False,
    }

# ---------- Public entry point ----------

def ask_finance_ai(df, question, return_trace=False, use_cache=True,
                   allow_direct=True):
    """Ask the copilot a question.

    Simple "how much did I spend on X" questions are answered directly with
    pandas (no API call) unless allow_direct=False; the evaluation turns
    this off so it measures the model.

    Returns the answer text, or a dict with response, model, tool_calls,
    knowledge_used, direct and cached when return_trace=True.
    Raises AIUnavailableError (with a UI-safe .user_message) if every
    model fails.
    """
    if allow_direct:
        direct = answer_directly(df, question)
        if direct is not None:
            return direct if return_trace else direct["response"]

    key = _cache_key(df, question)

    if use_cache:
        hit = _cache_get(key)
        if hit is not None:
            result = {**hit, "cached": True}
            return result if return_trace else result["response"]

    result = _ask_uncached(df, question)
    result["cached"] = False

    if use_cache:
        _cache_put(key, result)

    return result if return_trace else result["response"]


# ---------- Gemini Copilot with RAG and Tool Tracking ----------

def _ask_uncached(df, question):

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise AIUnavailableError(
            "The AI assistant isn't configured (missing API key). "
            "The dashboard still works.",
            kind="config",
        )

    client = make_client(api_key)

    # Get actual categories and months from the transaction data
    available_categories = sorted(
        df["Category"].dropna().astype(str).unique().tolist()
    )

    dates = pd.to_datetime(df["Date"], errors="coerce")
    available_months = sorted(
        dates.dropna().dt.strftime("%Y-%m").unique().tolist()
    )

    if not available_months:
        raise ValueError("No valid transaction months found.")

    # Retrieve financial knowledge only when the question can use it. Pure
    # transaction questions skip this step, which saves a full API call.
    # If retrieval fails (for example the embedding quota), still answer
    # from transaction data.
    knowledge_used = False
    deadline = time.monotonic() + TOTAL_TIME_BUDGET_SECONDS

    if needs_knowledge(question):
        try:
            retrieved_context = _retrieve_with_timeout(question)
            knowledge_used = True
        except Exception:
            retrieved_context = (
                "No knowledge-base passages could be retrieved right now."
            )
    else:
        retrieved_context = (
            "Not retrieved: this question is about the user's own "
            "transaction data, so use the analytics tools."
        )

    # ---------- RAG-enhanced Prompt ----------

    user_prompt = f"""
You are FinPilot, a personal finance assistant.

Answer the user's question using retrieved financial knowledge
when relevant.

SOURCE RULES:
- Cite sources using their exact title and URL from retrieved context.
- Never invent URLs, titles, or sources.
- Only cite sources that were actually retrieved.
- If retrieved context is insufficient, clearly state that.
- Do not treat retrieved passages as transaction data.

AVAILABLE TRANSACTION DATA:

Available expense categories:
{available_categories}

Available months in YYYY-MM format:
{available_months}

ANALYTICS TOOL RULES:
- Use Python analytics tools for transaction-related calculations.
- Choose only the tool needed to answer the question.
- Do not call multiple tools unnecessarily.
- Do not invent category names or month values.
- Use get_category_spending only for a category in the available list.
- For a specific merchant, brand or type of purchase (for example Swiggy,
  Uber or Netflix), or when the category is not in the list, call
  search_transactions with a short lowercase keyword.
- If search_transactions finds no matching transactions, say so plainly.
  Do not guess an amount.
- All amounts are in Indian rupees. Write money with the ₹ symbol and
  never use $.
- For month comparisons, use only months from the available months list.
- If the user asks to compare the latest two months, use the
  last two months in the available months list.
- If the user asks to compare the earliest and latest months,
  use the first and last months in the list.
- If the user says "compare my monthly expenses" without specifying
  months, compare the latest two available months.
- Do not repeatedly call a tool with the same arguments.
- Do not make up transaction amounts.

Retrieved Financial Knowledge:
{retrieved_context}

User Question:
{question}

When relevant, finish with a Sources section listing the
titles and URLs actually used.
"""

    # ---------- Python Analytics Tools ----------

    def get_category_spending(category: str) -> dict:
        """Calculate total spending and transaction count for a category."""

        matching_categories = {
            value.lower(): value for value in available_categories
        }

        normalized_category = category.strip().lower()

        if normalized_category not in matching_categories:
            return {
                "error": "Unknown category.",
                "available_categories": available_categories
            }

        actual_category = matching_categories[normalized_category]

        return category_spending(df, actual_category)

    def get_month_comparison(month1: str, month2: str) -> dict:
        """Compare expenses between two available months in YYYY-MM format."""

        if month1 not in available_months or month2 not in available_months:
            return {
                "error": "Invalid month supplied.",
                "available_months": available_months
            }

        if month1 == month2:
            return {
                "error": "Please provide two different months."
            }

        return compare_months(df, month1, month2)

    def get_top_categories() -> dict:
        """Return the five categories with highest spending."""

        return top_categories(df)

    def search_transactions_tool(keyword: str) -> dict:
        """Total expenses whose description contains a keyword."""

        keyword = str(keyword).strip()

        if len(keyword) < 2 or len(keyword) > 40:
            return {
                "error": "Keyword must be between 2 and 40 characters."
            }

        return search_transactions(df, keyword)

    tool_functions = {
        "get_category_spending": get_category_spending,
        "get_month_comparison": get_month_comparison,
        "get_top_categories": get_top_categories,
        "search_transactions": search_transactions_tool
    }

    # ---------- Tool Declarations ----------

    tool_declarations = [
        {
            "name": "get_category_spending",
            "description": (
                "Calculate spending for one specific expense category. "
                "Use when the user asks how much they spent in a category."
            ),
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "category": {
                        "type": "STRING",
                        "description": (
                            "An exact category from the available categories list."
                        )
                    }
                },
                "required": ["category"]
            }
        },
        {
            "name": "get_month_comparison",
            "description": (
                "Compare expenses between two months. "
                "Use only month values from the available months list, "
                "in YYYY-MM format."
            ),
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "month1": {
                        "type": "STRING",
                        "description": "First available month in YYYY-MM format."
                    },
                    "month2": {
                        "type": "STRING",
                        "description": "Second available month in YYYY-MM format."
                    }
                },
                "required": ["month1", "month2"]
            }
        },
        {
            "name": "get_top_categories",
            "description": (
                "Return the five categories with the highest expense totals. "
                "Use when the user asks for top or highest-spending categories."
            ),
            "parameters": {
                "type": "OBJECT",
                "properties": {}
            }
        },
        {
            "name": "search_transactions",
            "description": (
                "Find total spending on a specific merchant, brand or "
                "type of purchase by matching text in the transaction "
                "description. Use for questions such as 'how much did I "
                "spend on Swiggy', or when the requested category is not "
                "in the available categories list."
            ),
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "keyword": {
                        "type": "STRING",
                        "description": (
                            "A short lowercase merchant or purchase "
                            "keyword, for example swiggy or uber."
                        )
                    }
                },
                "required": ["keyword"]
            }
        }
    ]

    config = types.GenerateContentConfig(
        system_instruction=(
            "You are FinPilot, a personal finance analytics assistant. "
            "Use Python tools to calculate financial figures. "
            "Never invent transaction amounts, categories, or months. "
            "Choose only the necessary analytics tool. "
            "Normally make one analytics tool call per question. "
            "For month comparisons, use only the available YYYY-MM values "
            "provided in the user prompt. "
            "Explain results clearly and concisely. "
            "If a category is ambiguous, ask the user to clarify. "
            "Do not provide personalized investment recommendations. "
            "Use retrieved financial knowledge for general financial "
            "education and distinguish it from transaction analysis. "
            "All amounts are in Indian rupees: always write money with "
            "the ₹ symbol and never use $."
        ),
        tools=[
            types.Tool(
                function_declarations=tool_declarations
            )
        ],
        temperature=0.2,
        thinking_config=thinking_config()
    )

    # ---------- Model Fallback and Tool Tracking ----------

    failures = []      # raw messages, for logs only
    failure_kinds = [] # quota / busy / config / other
    skip = set()       # models whose daily quota is used up

    for model in _model_rounds(deadline, skip):

        tool_call_trace = []
        executed_calls = set()
        total_tool_calls = 0

        try:
            history = [
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_text(text=user_prompt)
                    ]
                )
            ]

            response = _generate_with_retry(
                client, model, history, config, deadline
            )

            for _ in range(MAX_TOOL_ROUNDS):

                if not response.candidates:
                    break

                candidate = response.candidates[0]
                content = candidate.content

                if not content or not content.parts:
                    break

                function_calls = [
                    part.function_call
                    for part in content.parts
                    if part.function_call
                ]

                if not function_calls:
                    break

                history.append(content)

                function_responses = []

                for function_call in function_calls:

                    function_name = function_call.name
                    arguments = dict(function_call.args or {})

                    call_signature = (
                        function_name,
                        tuple(sorted(
                            (key, str(value))
                            for key, value in arguments.items()
                        ))
                    )

                    call_success = False

                    if total_tool_calls >= MAX_TOTAL_TOOL_CALLS:
                        result = {
                            "error": "Maximum tool-call limit reached."
                        }

                    elif call_signature in executed_calls:
                        result = {
                            "error": "Duplicate tool call blocked."
                        }

                    elif function_name not in tool_functions:
                        result = {
                            "error": "Unknown function requested."
                        }

                    else:
                        executed_calls.add(call_signature)
                        total_tool_calls += 1

                        try:
                            result = tool_functions[function_name](
                                **arguments
                            )

                            call_success = "error" not in result

                        except Exception as tool_error:
                            result = {
                                "error": str(tool_error)
                            }

                    # Record tool name, arguments, result and success
                    tool_call_trace.append({
                        "tool_name": function_name,
                        "arguments": arguments,
                        "success": call_success,
                        "result": result
                    })

                    function_responses.append(
                        types.Part.from_function_response(
                            name=function_name,
                            response=result
                        )
                    )

                history.append(
                    types.Content(
                        role="user",
                        parts=function_responses
                    )
                )

                response = _generate_with_retry(
                    client, model, history, config, deadline
                )

            # Safely read the final text response
            try:
                final_text = response.text
            except Exception:
                final_text = None

            if final_text:
                _mark_model_ok(model)
                return {
                    "response": final_text,
                    "model": model,
                    "tool_calls": tool_call_trace,
                    "knowledge_used": knowledge_used,
                    "direct": False
                }

            failures.append(f"{model}: empty response")
            failure_kinds.append("other")

        except Exception as error:

            kind = _classify_error(error)
            failures.append(f"{model}: [{kind}] {error}")
            failure_kinds.append(kind)
            _mark_model(model, kind)

            # Quota (429) is per model: skip this one from now on, but the
            # next model may still work. A bad API key fails on every model.
            if kind == "quota":
                skip.add(model)
            if kind == "config":
                break

    _note_budget_exhausted(deadline, failures, failure_kinds)

    raise AIUnavailableError(
        _friendly_message(failure_kinds),
        kind=failure_kinds[-1] if failure_kinds else "other",
        details=failures,
        fallback_text=(
            format_guidance(retrieved_context) if knowledge_used else None
        ),
    )