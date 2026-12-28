import os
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

# Retry policy: only for temporary server-side problems (503 and friends).
RETRY_CODES = {500, 502, 503, 504}
MAX_RETRIES = 2            # extra attempts per model after the first try
BACKOFF_SECONDS = 1.5      # waits 1.5s, then 3s

# Answer cache: identical question on identical data costs zero API requests.
CACHE_TTL_SECONDS = 60 * 60
CACHE_MAX_ENTRIES = 100


# ---------- Errors ----------

class AIUnavailableError(RuntimeError):
    """Raised when no Gemini model could answer.

    user_message : short, safe text to show in the UI
    kind         : "quota" | "busy" | "config" | "other"
    details      : raw per-model errors, for logs only (never show to users)
    """

    def __init__(self, user_message, kind="other", details=None):
        super().__init__(user_message)
        self.user_message = user_message
        self.kind = kind
        self.details = details or []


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

    if isinstance(error, (TimeoutError, ConnectionError)):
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

def _generate_with_retry(client, model, history, config):
    """One generate_content call. Retries only temporary server errors."""
    for attempt in range(MAX_RETRIES + 1):
        try:
            return client.models.generate_content(
                model=model,
                contents=history,
                config=config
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

    for model in MODELS:
        try:
            return _generate_with_retry(client, model, contents, config)
        except Exception as error:
            kind = _classify_error(error)
            failures.append(f"{model}: [{kind}] {error}")
            kinds.append(kind)
            if kind == "config":
                break

    raise AIUnavailableError(
        _friendly_message(kinds),
        kind=kinds[-1] if kinds else "other",
        details=failures,
    )


# ---------- Public entry point ----------

def ask_finance_ai(df, question, return_trace=False, use_cache=True):
    """Ask the copilot a question.

    Returns the answer text, or a dict with response, model, tool_calls
    and cached when return_trace=True.
    Raises AIUnavailableError (with a UI-safe .user_message) if every
    model fails.
    """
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

    client = genai.Client(api_key=api_key)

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

    # Retrieve relevant financial knowledge. If retrieval fails (for
    # example the embedding quota), still answer from transaction data.
    try:
        retrieved_context = retrieve_context(question)
    except Exception:
        retrieved_context = (
            "No knowledge-base passages could be retrieved right now."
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
        temperature=0.2
    )

    # ---------- Model Fallback and Tool Tracking ----------

    failures = []      # raw messages, for logs only
    failure_kinds = [] # quota / busy / config / other

    for model in MODELS:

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
                client, model, history, config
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
                    client, model, history, config
                )

            # Safely read the final text response
            try:
                final_text = response.text
            except Exception:
                final_text = None

            if final_text:
                return {
                    "response": final_text,
                    "model": model,
                    "tool_calls": tool_call_trace
                }

            failures.append(f"{model}: empty response")
            failure_kinds.append("other")

        except Exception as error:

            kind = _classify_error(error)
            failures.append(f"{model}: [{kind}] {error}")
            failure_kinds.append(kind)

            # A bad API key fails on every model, so stop early.
            # Quota (429) is per model, so the next model may still work.
            if kind == "config":
                break

    raise AIUnavailableError(
        _friendly_message(failure_kinds),
        kind=failure_kinds[-1] if failure_kinds else "other",
        details=failures,
    )
