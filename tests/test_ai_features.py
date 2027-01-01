"""Offline tests for merchant search, AI categorization and starter data.

The Gemini client is faked, so no network or API key is needed.
"""
import json
from types import SimpleNamespace

import pandas as pd
import pytest

import finance_ai
from finance_ai import AIUnavailableError
from evaluation.ground_truth import (
    load_evaluation_data,
    merchant_spending_ground_truth,
)


@pytest.fixture
def df():
    return pd.DataFrame({
        "Date": pd.to_datetime(["2026-10-05", "2026-11-06", "2026-11-07", "2026-11-08"]),
        "Details": ["SWIGGY ORDER 123", "swiggy instamart", "Uber Ride", "Salary Credit"],
        "Amount": [100.0, 200.0, 50.0, 9000.0],
        "Debit/Credit": ["Debit", "Debit", "Debit", "Credit"],
        "Category": ["food", "food", "transport", "Uncategorized"],
    })


# ---------- merchant_spending ----------

def test_merchant_spending_matches_case_insensitively(df):
    result = finance_ai.merchant_spending(df, "swiggy")
    assert result == {"keyword": "swiggy", "total_spending": 300.0, "transaction_count": 2}


def test_merchant_spending_ignores_credits(df):
    assert finance_ai.merchant_spending(df, "salary")["transaction_count"] == 0


def test_merchant_spending_is_plain_text_not_regex(df):
    # "." must not behave like a wildcard
    assert finance_ai.merchant_spending(df, "sw.ggy")["transaction_count"] == 0


def test_merchant_spending_empty_keyword(df):
    assert finance_ai.merchant_spending(df, "  ")["total_spending"] == 0.0


def test_matches_independent_ground_truth(df):
    for keyword in ["swiggy", "uber", "nothing"]:
        assert finance_ai.merchant_spending(df, keyword) == merchant_spending_ground_truth(df, keyword)


def test_cache_fingerprint_changes_when_descriptions_change(df):
    changed = df.copy()
    changed.loc[0, "Details"] = "ZOMATO ORDER"
    assert finance_ai._data_fingerprint(df) != finance_ai._data_fingerprint(changed)


def test_public_search_transactions_matches_merchant_spending(df):
    assert finance_ai.search_transactions(df, " swiggy ") == finance_ai.merchant_spending(df, "swiggy")


# ---------- starter data / evaluation data ----------

def test_evaluation_rules_cover_all_demo_merchants():
    data = load_evaluation_data()
    debits = data[data["Debit/Credit"] == "Debit"]
    assert (debits["Category"] == "Uncategorized").sum() == 0
    assert debits["Category"].nunique() >= 5


def test_evaluation_uses_frozen_rules_not_the_apps_categories_file():
    from evaluation import ground_truth

    assert ground_truth.EVAL_CATEGORY_FILE.name == "eval_categories.json"
    assert ground_truth.EVAL_CATEGORY_FILE.exists()

    with open(ground_truth.EVAL_CATEGORY_FILE, encoding="utf-8") as file:
        frozen = set(json.load(file))

    used = set(load_evaluation_data()["Category"])
    assert used <= frozen | {"Uncategorized"}
    assert {"Food delivery", "Coffee", "Bills"} <= used


def test_evaluation_data_is_deterministic():
    first, second = load_evaluation_data(), load_evaluation_data()
    pd.testing.assert_frame_equal(first, second)
    assert first["Month"].max() == "2026-12"


# ---------- fake Gemini client ----------

@pytest.fixture
def gemini(monkeypatch):
    state = SimpleNamespace(script={}, calls=[], prompts=[], configs=[])

    class FakeClient:
        def __init__(self, api_key, **kwargs):
            self.models = self

        def generate_content(self, model, contents, config):
            state.calls.append(model)
            state.prompts.append(contents)
            state.configs.append(config)
            return state.script[model].pop(0)

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(finance_ai.genai, "Client", FakeClient)
    monkeypatch.setattr(finance_ai, "retrieve_context", lambda q: "context")
    monkeypatch.setattr(finance_ai.time, "sleep", lambda s: None)
    monkeypatch.setattr(finance_ai, "MODELS", ["m1"])
    finance_ai.clear_cache()
    yield state
    finance_ai.clear_cache()


def text_response(text):
    part = SimpleNamespace(function_call=None)
    return SimpleNamespace(
        candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))],
        text=text,
    )


def tool_response(name, args):
    call = SimpleNamespace(name=name, args=args)
    part = SimpleNamespace(function_call=call)
    return SimpleNamespace(
        candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))],
        text=None,
    )


# ---------- the model uses the new search tool ----------

def test_model_can_call_search_transactions(df, gemini):
    gemini.script = {"m1": [
        tool_response("search_transactions", {"keyword": "swiggy"}),
        text_response("You spent ₹300 on Swiggy."),
    ]}
    result = finance_ai.ask_finance_ai(df, "How much on Swiggy?", return_trace=True)
    call = result["tool_calls"][0]
    assert call["tool_name"] == "search_transactions"
    assert call["success"] is True
    assert call["result"]["total_spending"] == 300.0


def test_search_tool_rejects_tiny_keyword(df, gemini):
    gemini.script = {"m1": [
        tool_response("search_transactions", {"keyword": "a"}),
        text_response("Please be more specific."),
    ]}
    result = finance_ai.ask_finance_ai(df, "q", return_trace=True)
    assert result["tool_calls"][0]["success"] is False


def test_prompts_demand_rupees_not_dollars(df, gemini):
    gemini.script = {"m1": [text_response("ok")]}
    finance_ai.ask_finance_ai(df, "q")
    user_prompt = gemini.prompts[0][0].parts[0].text
    assert "₹" in gemini.configs[0].system_instruction
    assert "never use $" in gemini.configs[0].system_instruction
    assert "₹" in user_prompt


def test_prompt_mentions_search_tool_and_it_is_declared(df, gemini):
    gemini.script = {"m1": [text_response("ok")]}
    finance_ai.ask_finance_ai(df, "q")
    assert "search_transactions" in gemini.prompts[0][0].parts[0].text
    declared = gemini.configs[0].tools[0].function_declarations
    assert "search_transactions" in [d.name for d in declared]
