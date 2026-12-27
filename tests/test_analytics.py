
import pandas as pd
import pytest

from finance_ai import (
    category_spending,
    compare_months,
    top_categories
)


@pytest.fixture
def sample_transactions():

    return pd.DataFrame({
        "Date": [
            "2026-11-05",
            "2026-11-10",
            "2026-12-02",
            "2026-12-15",
            "2026-12-20"
        ],
        "Details": [
            "Swiggy",
            "Uber",
            "Amazon",
            "Netflix",
            "Starbucks"
        ],
        "Amount": [
            500.0,
            300.0,
            2000.0,
            649.0,
            400.0
        ],
        "Debit/Credit": [
            "Debit",
            "Debit",
            "Debit",
            "Debit",
            "Debit"
        ],
        "Category": [
            "Food",
            "Travel",
            "Shopping",
            "Entertainment",
            "Food"
        ]
    })


# ---------- Category Spending Tests ----------

def test_category_spending(sample_transactions):

    result = category_spending(
        sample_transactions,
        "Food"
    )

    assert result["category"] == "Food"
    assert result["total_spending"] == 900.0
    assert result["transaction_count"] == 2


def test_category_spending_case_insensitive(sample_transactions):

    result = category_spending(
        sample_transactions,
        "food"
    )

    assert result["total_spending"] == 900.0
    assert result["transaction_count"] == 2


def test_category_spending_unknown_category(sample_transactions):

    result = category_spending(
        sample_transactions,
        "Healthcare"
    )

    assert result["total_spending"] == 0.0
    assert result["transaction_count"] == 0


# ---------- Monthly Comparison Tests ----------

def test_compare_months(sample_transactions):

    result = compare_months(
        sample_transactions,
        "2026-11",
        "2026-12"
    )

    assert result["2026-11"] == 800.0
    assert result["2026-12"] == 3049.0
    assert result["difference"] == 2249.0


def test_compare_months_same_month(sample_transactions):

    result = compare_months(
        sample_transactions,
        "2026-11",
        "2026-11"
    )

    assert result["difference"] == 0.0


def test_compare_months_missing_month(sample_transactions):

    result = compare_months(
        sample_transactions,
        "2026-11",
        "2027-01"
    )

    assert result["2027-01"] == 0.0


# ---------- Top Categories Tests ----------

def test_top_categories(sample_transactions):

    result = top_categories(sample_transactions)

    assert result["Food"] == 900.0
    assert result["Shopping"] == 2000.0
    assert result["Entertainment"] == 649.0


def test_top_categories_order(sample_transactions):

    result = top_categories(sample_transactions)

    amounts = list(result.values())

    assert amounts == sorted(amounts, reverse=True)


# ---------- Debit and Credit Handling ----------

def test_category_spending_ignores_credits(sample_transactions):

    credit_row = pd.DataFrame([{
        "Date": "2026-12-25",
        "Details": "Salary",
        "Amount": 85000.0,
        "Debit/Credit": "Credit",
        "Category": "Food"
    }])

    df = pd.concat(
        [sample_transactions, credit_row],
        ignore_index=True
    )

    result = category_spending(df, "Food")

    assert result["total_spending"] == 900.0
    assert result["transaction_count"] == 2
