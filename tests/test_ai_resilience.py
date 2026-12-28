"""Offline tests for the Gemini fallback, retry, cache and quick-answer logic.

No network and no API key needed: the Gemini client is replaced by a fake.
"""
from types import SimpleNamespace

import pandas as pd
import pytest
from google.genai import errors as genai_errors

import finance_ai
from finance_ai import AIUnavailableError


class FakeAPIError(genai_errors.APIError):
    """A real APIError subclass with just a status code."""

    def __init__(self, code):
        Exception.__init__(self, f"{code} fake error")
        self.code = code


def fake_response(text):
    part = SimpleNamespace(function_call=None)
    content = SimpleNamespace(parts=[part])
    return SimpleNamespace(
        candidates=[SimpleNamespace(content=content)], text=text
    )


@pytest.fixture
def df():
    return pd.DataFrame({
        "Date": pd.to_datetime(["2026-10-05", "2026-11-06", "2026-11-07"]),
        "Details": ["a", "b", "c"],
        "Amount": [100.0, 200.0, 50.0],
        "Debit/Credit": ["Debit", "Debit", "Debit"],
        "Category": ["food", "food", "travel"],
    })


@pytest.fixture
def gemini(monkeypatch):
    """Script per-model outcomes: an exception to raise or text to return."""
    state = SimpleNamespace(script={}, calls=[])

    class FakeClient:
        def __init__(self, api_key):
            self.models = self

        def generate_content(self, model, contents, config):
            state.calls.append(model)
            outcome = state.script[model].pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return fake_response(outcome)

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(finance_ai.genai, "Client", FakeClient)
    monkeypatch.setattr(finance_ai, "retrieve_context", lambda q: "context")
    monkeypatch.setattr(finance_ai.time, "sleep", lambda s: None)
    monkeypatch.setattr(finance_ai, "MODELS", ["m1", "m2", "m3"])
    finance_ai.clear_cache()
    yield state
    finance_ai.clear_cache()


def ask(df, **kwargs):
    return finance_ai.ask_finance_ai(df, "How much on food?", return_trace=True, **kwargs)


def test_happy_path_uses_first_model(df, gemini):
    gemini.script = {"m1": ["hello"]}
    result = ask(df)
    assert result["response"] == "hello"
    assert result["model"] == "m1"
    assert result["cached"] is False
    assert gemini.calls == ["m1"]


def test_503_is_retried_on_same_model(df, gemini):
    gemini.script = {"m1": [FakeAPIError(503), "recovered"]}
    assert ask(df)["model"] == "m1"
    assert gemini.calls == ["m1", "m1"]


def test_persistent_503_falls_back_to_next_model(df, gemini):
    gemini.script = {"m1": [FakeAPIError(503)] * 3, "m2": ["from m2"]}
    assert ask(df)["model"] == "m2"
    assert gemini.calls == ["m1", "m1", "m1", "m2"]


def test_429_skips_retries_and_falls_back(df, gemini):
    gemini.script = {"m1": [FakeAPIError(429)], "m2": ["from m2"]}
    assert ask(df)["model"] == "m2"
    assert gemini.calls == ["m1", "m2"]


def test_all_quota_errors_give_friendly_message(df, gemini):
    gemini.script = {m: [FakeAPIError(429)] for m in ["m1", "m2", "m3"]}
    with pytest.raises(AIUnavailableError) as info:
        ask(df)
    err = info.value
    assert err.kind == "quota"
    assert "daily limit" in err.user_message
    assert "429" not in err.user_message          # raw error never shown
    assert len(err.details) == 3                  # but kept for logs


def test_bad_key_stops_immediately(df, gemini):
    gemini.script = {"m1": [FakeAPIError(403)]}
    with pytest.raises(AIUnavailableError) as info:
        ask(df)
    assert info.value.kind == "config"
    assert gemini.calls == ["m1"]


def test_missing_api_key_is_friendly(df, gemini, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY")
    with pytest.raises(AIUnavailableError) as info:
        ask(df)
    assert info.value.kind == "config"


def test_identical_question_is_served_from_cache(df, gemini):
    gemini.script = {"m1": ["first"]}
    first = finance_ai.ask_finance_ai(df, "How much on food?")
    second = finance_ai.ask_finance_ai(df, "  how MUCH on   food? ")
    assert first == second == "first"
    assert gemini.calls == ["m1"]                 # only one API call
    assert ask(df)["cached"] is True


def test_cache_resets_when_data_changes(df, gemini):
    gemini.script = {"m1": ["first", "second"]}
    assert finance_ai.ask_finance_ai(df, "q") == "first"
    changed = df.copy()
    changed.loc[0, "Amount"] = 999.0
    assert finance_ai.ask_finance_ai(changed, "q") == "second"


def test_use_cache_false_always_calls_api(df, gemini):
    gemini.script = {"m1": ["one", "two"]}
    finance_ai.ask_finance_ai(df, "q", use_cache=False)
    assert finance_ai.ask_finance_ai(df, "q", use_cache=False) == "two"


def test_failures_are_not_cached(df, gemini):
    gemini.script = {m: [FakeAPIError(429)] for m in ["m1", "m2", "m3"]}
    with pytest.raises(AIUnavailableError):
        finance_ai.ask_finance_ai(df, "q")
    gemini.script = {"m1": ["recovered"]}
    assert finance_ai.ask_finance_ai(df, "q") == "recovered"


def test_retrieval_failure_does_not_break_answer(df, gemini, monkeypatch):
    def broken(question):
        raise RuntimeError("embedding quota")

    monkeypatch.setattr(finance_ai, "retrieve_context", broken)
    gemini.script = {"m1": ["still answered"]}
    assert finance_ai.ask_finance_ai(df, "q") == "still answered"


# ---------- quick answers (no LLM) ----------

def test_quick_spending_by_category(df):
    text = finance_ai.quick_answer(df, "spending_by_category")
    assert "food" in text and "₹300" in text and "₹50" in text


def test_quick_latest_two_months(df):
    text = finance_ai.quick_answer(df, "latest_two_months")
    assert "2026-10" in text and "2026-11" in text and "₹150 more" in text


def test_quick_needs_two_months():
    one_month = pd.DataFrame({
        "Date": pd.to_datetime(["2026-11-01"]), "Details": ["x"],
        "Amount": [10.0], "Debit/Credit": ["Debit"], "Category": ["food"],
    })
    assert "two months" in finance_ai.quick_answer(one_month, "latest_two_months")


def test_quick_unknown_key_raises(df):
    with pytest.raises(ValueError):
        finance_ai.quick_answer(df, "nope")
