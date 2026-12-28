"""Manual smoke test that makes LIVE Gemini calls (uses API quota).

Run on purpose with:  python scripts/try_gemini_tools.py
It lives outside tests/ so pytest and CI never call the API.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.ground_truth import load_evaluation_data
from finance_ai import ask_finance_ai

TEST_QUESTIONS = [
    "How much did I spend in the Uncategorized category?",
    "Compare my expenses in the latest two available months.",
    "Which are my top spending categories?",
]


def main():
    df = load_evaluation_data()

    for index, question in enumerate(TEST_QUESTIONS, start=1):
        print(f"\n{'=' * 50}")
        print(f"TEST {index}: {question}")

        try:
            result = ask_finance_ai(df, question, return_trace=True)

            print("\nMODEL:", result["model"])
            print("\nAI RESPONSE:")
            print(result["response"])

            print("\nTOOL CALLS:")
            for call in result["tool_calls"]:
                print({
                    "tool": call["tool_name"],
                    "arguments": call["arguments"],
                    "success": call["success"],
                })

        except Exception as error:
            print("\nTEST ERROR:", getattr(error, "user_message", error))
            for detail in getattr(error, "details", []):
                print("  ", detail)


if __name__ == "__main__":
    main()
