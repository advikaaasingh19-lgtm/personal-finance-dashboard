import os
import json
import pandas as pd

from dotenv import load_dotenv
from google import genai
from google.genai import types

from rag import retrieve_context

load_dotenv()

# ---------- Model Configuration ----------

MODELS = [
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.8-flash"
]

MAX_TOOL_ROUNDS = 5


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


# ---------- Gemini Copilot with RAG ----------

def ask_finance_ai(df, question):

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY missing. Check your .env file."
        )

    client = genai.Client(api_key=api_key)

    # Retrieve relevant financial knowledge
    retrieved_context = retrieve_context(question)

    # Construct RAG-enhanced prompt
    user_prompt = f"""
You are FinPilot, a personal finance assistant.

Answer the user's question using the retrieved knowledge when relevant.

SOURCE RULES:
- Cite sources using their exact title and URL from the retrieved context.
- Never invent URLs, titles, or sources.
- Only cite sources that were actually retrieved.
- If retrieved context is insufficient, clearly state that.
- Do not treat retrieved passages as transaction data.

For transaction-related questions, use Python analytics tools.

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
        return category_spending(df, category)

    def get_month_comparison(month1: str, month2: str) -> dict:
        """Compare expenses between two months in YYYY-MM format."""
        return compare_months(df, month1, month2)

    def get_top_categories() -> dict:
        """Return the five categories with highest spending."""
        return top_categories(df)

    tool_functions = {
        "get_category_spending": get_category_spending,
        "get_month_comparison": get_month_comparison,
        "get_top_categories": get_top_categories
    }

    tool_declarations = [
        {
            "name": "get_category_spending",
            "description": "Calculate spending for a specific expense category.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "category": {
                        "type": "STRING",
                        "description": "Expense category name"
                    }
                },
                "required": ["category"]
            }
        },
        {
            "name": "get_month_comparison",
            "description": "Compare expenses between two months.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "month1": {
                        "type": "STRING",
                        "description": "First month in YYYY-MM format"
                    },
                    "month2": {
                        "type": "STRING",
                        "description": "Second month in YYYY-MM format"
                    }
                },
                "required": ["month1", "month2"]
            }
        },
        {
            "name": "get_top_categories",
            "description": "Find the five categories with highest spending.",
            "parameters": {
                "type": "OBJECT",
                "properties": {}
            }
        }
    ]

    config = types.GenerateContentConfig(
        system_instruction=(
            "You are FinPilot, a personal finance analytics assistant. "
            "Use Python tools to calculate financial figures. "
            "Never invent transaction amounts. "
            "Explain results clearly and concisely. "
            "If a category is ambiguous, ask the user to clarify. "
            "Do not provide personalized investment recommendations. "
            "Monthly comparisons must use YYYY-MM format. "
            "Use retrieved financial knowledge for general financial "
            "education and distinguish it from transaction analysis."
        ),
        tools=[
            types.Tool(
                function_declarations=tool_declarations
            )
        ],
        temperature=0.2
    )

    # ---------- Model Fallback ----------

    errors = []

    for model in MODELS:

        try:
            # Maintain complete conversation history
            history = [
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_text(text=user_prompt)
                    ]
                )
            ]

            response = client.models.generate_content(
                model=model,
                contents=history,
                config=config
            )

            # Handle tool calls
            for _ in range(MAX_TOOL_ROUNDS):

                candidate = response.candidates[0]
                content = candidate.content

                function_calls = [
                    part.function_call
                    for part in content.parts
                    if part.function_call
                ]

                # No further tool calls
                if not function_calls:
                    break

                # Add model response to conversation history
                history.append(content)

                function_responses = []

                for function_call in function_calls:

                    function_name = function_call.name
                    arguments = dict(function_call.args or {})

                    if function_name not in tool_functions:
                        result = {
                            "error": "Unknown function requested"
                        }
                    else:
                        try:
                            result = tool_functions[
                                function_name
                            ](**arguments)

                        except Exception as tool_error:
                            result = {
                                "error": str(tool_error)
                            }

                    function_responses.append(
                        types.Part.from_function_response(
                            name=function_name,
                            response=result
                        )
                    )

                # Add tool results to conversation history
                history.append(
                    types.Content(
                        role="user",
                        parts=function_responses
                    )
                )

                # Ask Gemini to continue with tool results
                response = client.models.generate_content(
                    model=model,
                    contents=history,
                    config=config
                )

            if response.text:
                return response.text

            errors.append(
                f"{model}: Model returned an empty response"
            )

        except Exception as error:

            errors.append(
                f"{model}: {str(error)}"
            )

    raise RuntimeError(
        "All Gemini models failed:\n"
        + "\n".join(errors)
    )
