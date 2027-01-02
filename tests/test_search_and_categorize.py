import pandas as pd

from ai_categorize import (
    acceptance, apply_suggestions, clean, parse_suggestions,
    uncategorized_merchants,
)
from finance_ai import _data_fingerprint, search_transactions


def frame():
    return pd.DataFrame({
        "Date": ["2026-11-01"] * 4,
        "Details": ["SWIGGY 1234567", "Swiggy Order", "Uber", "Swiggy refund"],
        "Amount": [100.0, 200.0, 50.0, 999.0],
        "Debit/Credit": ["Debit", "Debit", "Debit", "Credit"],
        "Category": ["Uncategorized"] * 4,
    })


def test_search_ignores_case_and_credits():
    result = search_transactions(frame(), " swiggy ")
    assert (result["total_spending"], result["transaction_count"]) == (300.0, 2)


def test_empty_or_unknown_keyword_matches_nothing():
    assert search_transactions(frame(), "")["transaction_count"] == 0
    assert search_transactions(frame(), "etihad")["total_spending"] == 0.0


def test_cache_changes_when_descriptions_change():
    other = frame()
    other.loc[0, "Details"] = "Zomato"
    assert _data_fingerprint(frame()) != _data_fingerprint(other)


def test_long_numbers_removed_and_biggest_first():
    assert clean("SWIGGY 1234567") == "SWIGGY"
    assert uncategorized_merchants(frame()) == ["Swiggy Order", "SWIGGY", "Uber"]


def test_parse_drops_bad_suggestions():
    text = ('[{"id":0,"category":"food"},{"id":9,"category":"Food"},'
            '{"id":1,"category":"Crypto"}]')
    assert parse_suggestions(text, ["a", "b"], ["Food"]) == {"a": "Food"}


def test_apply_learns_original_description():
    categories = {"Uncategorized": []}
    result = apply_suggestions(frame(), categories, {"SWIGGY": "Food"})
    assert categories["Food"] == ["SWIGGY 1234567"]
    assert result.loc[0, "Category"] == "Food"
    assert result.loc[2, "Category"] == "Uncategorized"


def test_acceptance_counts_edits_and_skips_as_misses():
    suggested = {"a": "Food", "b": "Travel", "c": "Bills"}
    assert acceptance(suggested, {"a": "Food", "b": "Food"}) == (1, 3)
