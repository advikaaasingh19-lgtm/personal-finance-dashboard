
from evaluation.ground_truth import load_evaluation_data
from finance_ai import ask_finance_ai

df = load_evaluation_data()

test_questions = [
    "How much did I spend in the Uncategorized category?",
    "Compare my expenses in the latest two available months.",
    "Which are my top spending categories?"
]

for index, question in enumerate(test_questions, start=1):
    print(f"\n{'=' * 50}")
    print(f"TEST {index}: {question}")

    try:
        result = ask_finance_ai(
            df,
            question,
            return_trace=True
        )

        print("\nMODEL:", result["model"])
        print("\nAI RESPONSE:")
        print(result["response"])

        print("\nTOOL CALLS:")
        for call in result["tool_calls"]:
            print({
                "tool": call["tool_name"],
                "arguments": call["arguments"],
                "success": call["success"]
            })

    except Exception as error:
        print("\nTEST ERROR:", error)
