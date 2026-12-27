
import json
from pathlib import Path

import pandas as pd
from demo_data import demo_data


BASE_DIR = Path(__file__).resolve().parent.parent


def load_evaluation_data():
    """Load demo transactions and apply the project's category rules."""
    df = demo_data().copy()

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce").fillna(0)

    with open(BASE_DIR / "categories.json", "r", encoding="utf-8") as file:
        category_rules = json.load(file)

    df["Category"] = "Uncategorized"

    for category, keywords in category_rules.items():
        if category == "Uncategorized":
            continue

        for keyword in keywords:
            if not keyword.strip():
                continue

            matches = df["Details"].astype(str).str.contains(
                keyword,
                case=False,
                regex=False,
                na=False
            )
            df.loc[matches, "Category"] = category

    df["Month"] = df["Date"].dt.strftime("%Y-%m")

    return df


def category_spending_ground_truth(df, category):
    """Calculate actual spending for a category."""
    expenses = df[
        df["Debit/Credit"].astype(str).str.strip().str.lower() == "debit"
    ]

    selected = expenses[
        expenses["Category"].astype(str).str.strip().str.lower()
        == category.strip().lower()
    ]

    return {
        "category": category,
        "total_spending": round(float(selected["Amount"].sum()), 2),
        "transaction_count": int(len(selected))
    }


def compare_months_ground_truth(df, month1, month2):
    """Calculate spending totals and difference between two months."""
    expenses = df[
        df["Debit/Credit"].astype(str).str.strip().str.lower() == "debit"
    ]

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


def top_categories_ground_truth(df):
    """Return the five categories with the highest spending."""
    expenses = df[
        df["Debit/Credit"].astype(str).str.strip().str.lower() == "debit"
    ]

    totals = expenses.groupby("Category")["Amount"].sum()

    return {
        str(category): round(float(amount), 2)
        for category, amount in
        totals.sort_values(ascending=False).head(5).items()
    }


def resolve_month_arguments(arguments, df):
    """Replace dynamic month placeholders with actual dataset months."""
    arguments = arguments.copy()

    months = sorted(df["Month"].dropna().unique())

    replacements = {
        "__LATEST_MONTH__": months[-1] if months else None,
        "__PREVIOUS_MONTH__": months[-2] if len(months) >= 2 else None,
        "__OLDEST_MONTH__": months[0] if months else None,
    }

    for key, value in arguments.items():
        if value in replacements:
            arguments[key] = replacements[value]

    return arguments
