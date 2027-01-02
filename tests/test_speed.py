"""Offline tests for the speed work: timeouts, time budget, skipped lookups,
and direct (no-API) answers. The Gemini client is faked."""
from types import SimpleNamespace

import socket
import threading
import time

import pandas as pd
import pytest

import finance_ai
from finance_ai import AIUnavailableError, answer_directly, needs_knowledge
from evaluation.ground_truth import load_evaluation_data, merchant_spending_ground_truth


@pytest.fixture
def df():
    return pd.DataFrame({
        "Date": pd.to_datetime(["2026-10-05", "2026-11-06", "2026-11-07", "2026-11-08"]),
        "Details": ["SWIGGY ORDER 1", "swiggy instamart", "Uber Ride", "Salary Credit"],
        "Amount": [100.0, 200.0, 50.0, 9000.0],
        "Debit/Credit": ["Debit", "Debit", "Debit", "Credit"],
        "Category": ["Food delivery", "Food delivery", "Transport", "Uncategorized"],
    })


def text_response(text):
    part = SimpleNamespace(function_call=None)
    return SimpleNamespace(
        candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))], text=text)


@pytest.fixture
def gemini(monkeypatch):
    state = SimpleNamespace(script={}, calls=[], client_kwargs=[], retrievals=[], configs=[])

    class FakeClient:
        def __init__(self, api_key, **kwargs):
            state.client_kwargs.append(kwargs)
            self.models = self

        def generate_content(self, model, contents, config):
            state.calls.append(model)
            state.configs.append(config)
            outcome = state.script[model].pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return text_response(outcome)

    def fake_retrieve(question):
        state.retrievals.append(question)
        return "context"

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(finance_ai.genai, "Client", FakeClient)
    monkeypatch.setattr(finance_ai, "retrieve_context", fake_retrieve)
    monkeypatch.setattr(finance_ai.time, "sleep", lambda s: None)
    monkeypatch.setattr(finance_ai, "MODELS", ["m1", "m2"])
    finance_ai.clear_cache()
    yield state
    finance_ai.clear_cache()


# ---------- timeouts ----------

def test_client_is_created_with_a_request_timeout(df, gemini):
    gemini.script = {"m1": ["ok"]}
    finance_ai.ask_finance_ai(df, "Tell me about my spending habits")
    options = gemini.client_kwargs[0]["http_options"]
    assert options.timeout == finance_ai.REQUEST_TIMEOUT_MS
    assert 0 < options.timeout <= 30_000


# Mimic the class names used by httpx-style libraries. The real SDK raises
# its own bundled copy (httpx2), so classification must go by class name.
class TransportError(Exception):
    pass


class TimeoutException(TransportError):
    pass


class ReadTimeout(TimeoutException):
    pass


class ConnectError(TransportError):
    pass


def test_network_timeouts_are_treated_as_busy_and_fall_back(df, gemini):
    gemini.script = {"m1": [ReadTimeout("slow")], "m2": ["from m2"]}
    result = finance_ai.ask_finance_ai(df, "q", return_trace=True)
    assert result["model"] == "m2"


def test_connection_errors_are_busy_not_crashes(df, gemini):
    gemini.script = {m: [ConnectError("down")] * 2 for m in ["m1", "m2"]}
    with pytest.raises(AIUnavailableError) as info:
        finance_ai.ask_finance_ai(df, "q")
    assert info.value.kind == "busy"
    assert "busy" in info.value.user_message


def test_time_budget_stops_work_early(df, gemini, monkeypatch):
    monkeypatch.setattr(finance_ai, "TOTAL_TIME_BUDGET_SECONDS", 0)
    gemini.script = {"m1": ["never used"], "m2": ["never used"]}
    with pytest.raises(AIUnavailableError) as info:
        finance_ai.ask_finance_ai(df, "q")
    assert info.value.kind == "busy"
    assert gemini.calls == []          # no request was even attempted


# ---------- skipping the knowledge lookup ----------

@pytest.mark.parametrize("question, expected", [
    ("How much did I spend on Swiggy?", False),
    ("Compare my expenses in the latest two months.", False),
    ("Which are my top spending categories?", False),
    ("What is the 50/30/20 rule?", True),
    ("Is my food spending reasonable?", True),
    ("How can I save more money?", True),
    ("Tell me something interesting", True),     # unclear: keep the lookup
])
def test_needs_knowledge(question, expected):
    assert needs_knowledge(question) is expected


def test_data_questions_skip_retrieval_but_guidance_questions_use_it(df, gemini):
    gemini.script = {"m1": ["a", "b"]}
    data = finance_ai.ask_finance_ai(
        df, "Compare my expenses in the latest two months.", return_trace=True)
    assert data["knowledge_used"] is False and gemini.retrievals == []

    guide = finance_ai.ask_finance_ai(
        df, "What is the 50/30/20 rule?", return_trace=True)
    assert guide["knowledge_used"] is True and len(gemini.retrievals) == 1


# ---------- direct answers (no API call) ----------

def test_direct_answer_for_a_merchant(df):
    result = answer_directly(df, "How much did I spend on Swiggy?")
    assert result["direct"] is True
    assert "₹300.00" in result["response"] and "2 transactions" in result["response"]
    assert result["tool_calls"][0]["result"] == merchant_spending_ground_truth(df, "swiggy") | {"keyword": "Swiggy"}


def test_direct_answer_for_a_category(df):
    result = answer_directly(df, "How much money did I spend on food delivery?")
    assert result["tool_calls"][0]["tool_name"] == "get_category_spending"
    assert "₹300.00" in result["response"]


@pytest.mark.parametrize("question", [
    "How much did I spend on food?",                  # ambiguous: part of "Food delivery"
    "How much did I spend on Swiggy last month?",     # time filter: needs the AI
    "How much did I spend in October?",               # no merchant match
    "How much did I spend on Zepto?",                 # unknown merchant
    "How much did I spend on salary?",                # credit, not an expense
    "Tell me something about my spending.",           # not a simple pattern
    "How much did I spend on a?",                     # keyword too short
])
def test_direct_answers_refuse_anything_uncertain(df, question):
    assert answer_directly(df, question) is None


def test_direct_answers_need_no_api_key_or_network(df, gemini, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY")
    answer = finance_ai.ask_finance_ai(df, "How much did I spend on Uber?")
    assert "₹50.00" in answer
    assert gemini.calls == [] and gemini.client_kwargs == []


def test_allow_direct_false_always_uses_the_model(df, gemini):
    gemini.script = {"m1": ["from the model"]}
    result = finance_ai.ask_finance_ai(
        df, "How much did I spend on Swiggy?", return_trace=True, allow_direct=False)
    assert result["model"] == "m1" and result["direct"] is False


def test_direct_answer_matches_evaluation_ground_truth():
    data = load_evaluation_data()
    for keyword in ["swiggy", "starbucks", "uber", "netflix", "amazon", "zomato"]:
        direct = answer_directly(data, f"How much did I spend on {keyword}?")
        expected = merchant_spending_ground_truth(data, keyword)
        assert direct["tool_calls"][0]["result"]["total_spending"] == expected["total_spending"]
        assert direct["tool_calls"][0]["result"]["transaction_count"] == expected["transaction_count"]


def test_ambiguous_word_is_left_to_the_ai_even_when_a_merchant_matches(df):
    # "Food Court" matches the keyword "food", but the user may well mean the
    # whole "Food delivery" category, so a confident direct answer is unsafe.
    extra = pd.DataFrame({
        "Date": pd.to_datetime(["2026-11-09"]), "Details": ["FOOD COURT 12"],
        "Amount": [75.0], "Debit/Credit": ["Debit"], "Category": ["Uncategorized"],
    })
    both = pd.concat([df, extra], ignore_index=True)
    assert finance_ai.merchant_spending(both, "food")["transaction_count"] == 1
    assert answer_directly(both, "How much did I spend on food?") is None


def test_real_httpx_errors_are_busy_too():
    httpx = pytest.importorskip("httpx")
    assert finance_ai._classify_error(httpx.ReadTimeout("x")) == "busy"
    assert finance_ai._classify_error(httpx.ConnectError("x")) == "busy"


def test_unrelated_errors_are_not_busy():
    assert finance_ai._classify_error(ValueError("bug")) == "other"


# ---------- the real SDK against a server that never answers ----------

@pytest.fixture
def stalled_server():
    """A local server that accepts connections and then says nothing."""
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(20)
    held = []

    def accept_forever():
        while True:
            try:
                held.append(server.accept())
            except OSError:
                return

    threading.Thread(target=accept_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.getsockname()[1]}"
    server.close()


def test_real_sdk_timeout_gives_up_quickly_with_a_busy_message(df, stalled_server, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.setenv("GEMINI_BASE_URL", stalled_server)
    monkeypatch.setattr(finance_ai, "retrieve_context", lambda q: "context")
    monkeypatch.setattr(finance_ai, "REQUEST_TIMEOUT_MS", 800)
    monkeypatch.setattr(finance_ai, "BACKOFF_SECONDS", 0.05)
    monkeypatch.setattr(finance_ai, "MODELS", ["m1", "m2"])
    finance_ai.clear_cache()

    started = time.time()
    with pytest.raises(AIUnavailableError) as info:
        finance_ai.ask_finance_ai(df, "Tell me about my spending habits", use_cache=False)

    assert time.time() - started < 15            # it did not hang
    assert info.value.kind == "busy"             # and it is explained as "busy"
    assert "busy" in info.value.user_message


# ---------- the knowledge lookup can never stall an answer ----------

def test_slow_knowledge_lookup_is_abandoned(df, gemini, monkeypatch):
    monkeypatch.setattr(finance_ai, "RETRIEVAL_TIMEOUT_SECONDS", 0.2)
    # time.sleep is patched to a no-op by the fixture, so wait on an event.
    monkeypatch.setattr(finance_ai, "retrieve_context", lambda q: threading.Event().wait(5))
    gemini.script = {"m1": ["answered without the knowledge base"]}

    started = time.time()
    result = finance_ai.ask_finance_ai(df, "What is the 50/30/20 rule?", return_trace=True)

    assert time.time() - started < 3
    assert result["response"].startswith("answered")
    assert result["knowledge_used"] is False


# ---------- category overviews answered without the AI ----------

@pytest.fixture
def two_months():
    return pd.DataFrame({
        "Date": pd.to_datetime(["2026-10-05", "2026-11-06", "2026-11-07", "2026-11-08"]),
        "Details": ["a", "b", "c", "d"],
        "Amount": [100.0, 200.0, 50.0, 30.0],
        "Debit/Credit": ["Debit", "Debit", "Debit", "Debit"],
        "Category": ["Food delivery", "Food delivery", "Transport", "Bills"],
    })


@pytest.mark.parametrize("question, tool", [
    ("Which are my top spending categories?", "get_top_categories"),
    ("What are my highest spending categories?", "get_top_categories"),
    ("Which categories do I spend the most on?", "get_top_categories"),
    ("How much did I spend in each category?", "spending_by_category"),
    ("Give me a breakdown of my spending by category.", "spending_by_category"),
    ("Compare my expenses in the latest two months.", "get_month_comparison"),
    ("Compare my monthly expenses.", "get_month_comparison"),
])
def test_category_overviews_are_answered_directly(two_months, question, tool):
    result = answer_directly(two_months, question)
    assert result["direct"] is True
    assert result["tool_calls"][0]["tool_name"] == tool
    assert "₹" in result["response"]


@pytest.mark.parametrize("question", [
    "Which are my top spending categories in October?",      # a month: shortcut would ignore it
    "What were my top categories last month?",
    "Compare my expenses between October and November.",
    "Compare my expenses from the earliest and latest months.",
    "How much did I spend in each category in 2026?",
    "Which merchants do I spend the most on?",               # not categories
    "Where am I spending the most money?",
])
def test_overviews_refuse_questions_with_extra_conditions(two_months, question):
    assert answer_directly(two_months, question) is None


def test_overview_values_match_the_analytics_functions(two_months):
    top = answer_directly(two_months, "Which are my top spending categories?")
    assert top["tool_calls"][0]["result"] == finance_ai.top_categories(two_months)
    comparison = answer_directly(two_months, "Compare my monthly expenses.")
    assert comparison["tool_calls"][0]["result"] == finance_ai.compare_months(two_months, "2026-10", "2026-11")


def test_comparison_needs_two_months_of_data():
    one_month = pd.DataFrame({
        "Date": pd.to_datetime(["2026-11-06"]), "Details": ["b"], "Amount": [200.0],
        "Debit/Credit": ["Debit"], "Category": ["Food delivery"]})
    assert answer_directly(one_month, "Compare my monthly expenses.") is None


def test_overviews_work_with_no_api_key(two_months, gemini, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY")
    answer = finance_ai.ask_finance_ai(two_months, "Which are my top spending categories?")
    assert "Food delivery" in answer and gemini.calls == []


# ---------- limits are configurable and respected per request ----------

def test_limits_can_be_set_from_the_environment(monkeypatch):
    monkeypatch.setenv("GEMINI_TIMEOUT_SECONDS", "45")
    assert finance_ai._env_number("GEMINI_TIMEOUT_SECONDS", 30) == 45
    for bad in ["", "abc", "0", "-5"]:
        monkeypatch.setenv("GEMINI_TIMEOUT_SECONDS", bad)
        assert finance_ai._env_number("GEMINI_TIMEOUT_SECONDS", 30) == 30
    monkeypatch.delenv("GEMINI_TIMEOUT_SECONDS")
    assert finance_ai._env_number("GEMINI_TIMEOUT_SECONDS", 30) == 30


def test_each_request_gets_the_full_timeout_when_time_allows(df, gemini):
    gemini.script = {"m1": ["ok"]}
    finance_ai.ask_finance_ai(df, "Tell me about my spending habits")
    assert gemini.configs[0].http_options.timeout == finance_ai.REQUEST_TIMEOUT_MS


def test_a_request_never_outlasts_the_remaining_budget(df, gemini, monkeypatch):
    monkeypatch.setattr(finance_ai, "TOTAL_TIME_BUDGET_SECONDS", 12)
    gemini.script = {"m1": ["ok"]}
    finance_ai.ask_finance_ai(df, "Tell me about my spending habits")
    assert gemini.configs[0].http_options.timeout <= 12_000
    assert gemini.configs[0].http_options.timeout < finance_ai.REQUEST_TIMEOUT_MS


def test_real_sdk_request_is_cut_off_at_the_remaining_budget(df, stalled_server, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.setenv("GEMINI_BASE_URL", stalled_server)
    monkeypatch.setattr(finance_ai, "retrieve_context", lambda q: "context")
    monkeypatch.setattr(finance_ai, "REQUEST_TIMEOUT_MS", 60_000)   # a long per-request limit...
    monkeypatch.setattr(finance_ai, "TOTAL_TIME_BUDGET_SECONDS", 2)  # ...but only 2 seconds in total
    monkeypatch.setattr(finance_ai, "MIN_ATTEMPT_SECONDS", 0.5)
    monkeypatch.setattr(finance_ai, "MODEL_PASSES", 1)
    monkeypatch.setattr(finance_ai, "MODELS", ["m1"])
    finance_ai.clear_cache()

    started = time.time()
    with pytest.raises(AIUnavailableError) as info:
        finance_ai.ask_finance_ai(df, "Tell me about my spending habits", use_cache=False)

    assert time.time() - started < 8          # not 60 seconds
    assert info.value.kind == "busy"


# ---------- optional "thinking" limit ----------

def test_thinking_is_off_by_default(monkeypatch):
    monkeypatch.delenv("GEMINI_THINKING_BUDGET", raising=False)
    monkeypatch.delenv("GEMINI_THINKING_LEVEL", raising=False)
    assert finance_ai.thinking_config() is None


def test_thinking_budget_and_level_can_be_set(monkeypatch):
    monkeypatch.setenv("GEMINI_THINKING_BUDGET", "0")
    assert finance_ai.thinking_config().thinking_budget == 0
    monkeypatch.delenv("GEMINI_THINKING_BUDGET")
    monkeypatch.setenv("GEMINI_THINKING_LEVEL", "low")
    assert str(finance_ai.thinking_config().thinking_level).endswith("LOW")


@pytest.mark.parametrize("name, value", [
    ("GEMINI_THINKING_BUDGET", "lots"),
    ("GEMINI_THINKING_LEVEL", "ultra-mega"),
])
def test_invalid_thinking_settings_are_ignored(monkeypatch, name, value):
    monkeypatch.delenv("GEMINI_THINKING_BUDGET", raising=False)
    monkeypatch.delenv("GEMINI_THINKING_LEVEL", raising=False)
    monkeypatch.setenv(name, value)
    assert finance_ai.thinking_config() is None


def test_thinking_setting_reaches_the_request(df, gemini, monkeypatch):
    monkeypatch.setenv("GEMINI_THINKING_BUDGET", "0")
    gemini.script = {"m1": ["ok"]}
    finance_ai.ask_finance_ai(df, "Tell me about my spending habits")
    assert gemini.configs[0].thinking_config.thinking_budget == 0


# ---------- guidance shown when the AI is unavailable ----------

CONTEXT = (
    "Source title: Budgeting Basics\nSource URL: https://example.com/budget\n"
    "Similarity distance: 0.2100\nRetrieved passage:\nThe 50/30/20 rule splits income.\n\n"
    "Source title: Saving Tips\nSource URL: https://example.com/save\n"
    "Similarity distance: 0.3000\nRetrieved passage:\n" + "Save early. " * 100
)


def test_guidance_is_formatted_with_titles_links_and_limits():
    text = finance_ai.format_guidance(CONTEXT)
    assert "**Budgeting Basics** ([source](https://example.com/budget))" in text
    assert "> The 50/30/20 rule splits income." in text
    assert "**Saving Tips**" in text
    assert text.count("Save early.") < 100 and text.endswith("…")   # long passage trimmed


@pytest.mark.parametrize("junk", ["", None, "context", "random text without sources"])
def test_unparseable_guidance_gives_none(junk):
    assert finance_ai.format_guidance(junk) is None


def test_failed_guidance_question_still_returns_retrieved_passages(df, gemini, monkeypatch):
    monkeypatch.setattr(finance_ai, "retrieve_context", lambda q: CONTEXT)
    gemini.script = {m: [ReadTimeout("x")] * 2 for m in ["m1", "m2"]}
    with pytest.raises(AIUnavailableError) as info:
        finance_ai.ask_finance_ai(df, "What is the 50/30/20 rule?")
    assert "Budgeting Basics" in info.value.fallback_text
    assert info.value.kind == "busy"


def test_failed_data_question_has_no_guidance(df, gemini, monkeypatch):
    monkeypatch.setattr(finance_ai, "retrieve_context", lambda q: CONTEXT)
    gemini.script = {m: [ReadTimeout("x")] * 2 for m in ["m1", "m2"]}
    with pytest.raises(AIUnavailableError) as info:
        finance_ai.ask_finance_ai(df, "Compare my expenses between October and November.")
    assert info.value.fallback_text is None
