
import os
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
MAX_TOTAL_TOOL_CALLS = 5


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


# ---------- Gemini Copilot with RAG and Tool Tracking ----------

def ask_finance_ai(df, question, return_trace=False):

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY missing. Check your .env file."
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

    # Retrieve relevant financial knowledge
    retrieved_context = retrieve_context(question)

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

    tool_functions = {
        "get_category_spending": get_category_spending,
        "get_month_comparison": get_month_comparison,
        "get_top_categories": get_top_categories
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
            "education and distinguish it from transaction analysis."
        ),
        tools=[
            types.Tool(
                function_declarations=tool_declarations
            )
        ],
        temperature=0.2
    )

    # ---------- Model Fallback and Tool Tracking ----------

    errors = []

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

            response = client.models.generate_content(
                model=model,
                contents=history,
                config=config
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

                response = client.models.generate_content(
                    model=model,
                    contents=history,
                    config=config
                )

            # Safely read the final text response
            try:
                final_text = response.text
            except Exception:
                final_text = None

            if final_text:

                if return_trace:
                    return {
                        "response": final_text,
                        "model": model,
                        "tool_calls": tool_call_trace
                    }

                return final_text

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
