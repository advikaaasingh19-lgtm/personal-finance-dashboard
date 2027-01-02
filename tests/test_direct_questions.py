"""Phrasings answered without the AI, and the safety rules around them."""
import pandas as pd
import pytest

import finance_ai
from finance_ai import answer_directly
from evaluation.ground_truth import load_evaluation_data


@pytest.fixture(scope="module")
def data():
    return load_evaluation_data()


@pytest.mark.parametrize("question, keyword", [
    ("How much did I spend on Uber?", "Uber"),
    ("How much have I spent on Uber?", "Uber"),          # "spent", not only "spend"
    ("how much have i spent on netflix", "netflix"),
    ("What is my total spending on Starbucks?", "Starbucks"),
    ("What is my total expenses on Uber?", "Uber"),
    # Casual phrasings
    ("how much i spent on uber", "uber"),
    ("how much spent on uber", "uber"),
    ("how much do i spend on starbucks", "starbucks"),
    ("total spent on uber", "uber"),
    ("my total expenses for uber", "uber"),
    ("spent on uber", "uber"),
    ("i spent on uber", "uber"),
    ("my spending on uber", "uber"),
    ("spending on netflix", "netflix"),
])
def test_merchant_phrasings_are_answered_directly(data, question, keyword):
    result = answer_directly(data, question)
    assert result["direct"] is True
    call = result["tool_calls"][0]
    assert call["tool_name"] == "search_transactions"
    assert call["result"] == finance_ai.merchant_spending(data, keyword)


@pytest.mark.parametrize("question, category", [
    ("How much did I spend on food delivery?", "Food delivery"),
    ("What is my total Fitness spending?", "Fitness"),
    ("What is my total food delivery spending?", "Food delivery"),
])
def test_category_phrasings_use_the_real_tools_argument_name(data, question, category):
    result = answer_directly(data, question)
    call = result["tool_calls"][0]
    assert call["tool_name"] == "get_category_spending"
    assert call["arguments"] == {"category": category}          # not "categories"
    assert call["result"] == finance_ai.category_spending(data, category)
    assert f"₹{call['result']['total_spending']:,.2f}" in result["response"]


@pytest.mark.parametrize("question", [
    "how much did i spendt on uber?",            # typo must not be accepted
    "What is my total food spending?",           # ambiguous: part of "Food delivery"
    "What is my total monthly spending?",        # not a merchant or category
    "What is my total October spending?",
    "How much did I spend on Uber last month?",  # extra condition
    # Cautious exclusions for casual phrasings
    "how much i spent in october",               # no merchant
    "how much i spent on uber last month",       # extra condition
    "total spent on uber last month",            # extra condition
    "how much i spent on uber and ola",          # two things at once
    "spent on uber and swiggy",                  # two things at once
])
def test_uncertain_questions_go_to_the_ai(data, question):
    assert answer_directly(data, question) is None


def test_category_with_no_spending_is_not_answered_directly():
    df = pd.DataFrame({
        "Date": pd.to_datetime(["2026-11-01"]), "Details": ["Salary"], "Amount": [100.0],
        "Debit/Credit": ["Credit"], "Category": ["Bills"]})
    assert answer_directly(df, "What is my total Bills spending?") is None