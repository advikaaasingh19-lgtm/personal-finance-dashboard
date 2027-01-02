
import json
import re
import sys
from pathlib import Path

import pandas as pd

# Allow imports from the main project folder
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from finance_ai import (
    ask_finance_ai,
    category_spending,
    compare_months,
    top_categories,
    merchant_spending
)

from rag import retrieve_context

from evaluation.ground_truth import (
    load_evaluation_data,
    category_spending_ground_truth,
    compare_months_ground_truth,
    top_categories_ground_truth,
    merchant_spending_ground_truth,
    resolve_month_arguments
)

from evaluation.metrics import (
    compare_results,
    calculate_numerical_accuracy,
    calculate_hit_rate
)


EVALUATION_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EVALUATION_DIR / "results"

# Keep False while Gemini generation quota is exhausted.
# Change to True after your quota resets.
RUN_GEMINI_EVALUATION = False


# ---------- Load Questions ----------

def load_questions():
    path = EVALUATION_DIR / "questions.json"

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


# ---------- Analytics Evaluation ----------

def run_analytics_evaluation(df, questions):

    results = []

    actual_functions = {
        "get_category_spending": category_spending,
        "get_month_comparison": compare_months,
        "get_top_categories": top_categories,
        "search_transactions": merchant_spending
    }

    ground_truth_functions = {
        "get_category_spending": category_spending_ground_truth,
        "get_month_comparison": compare_months_ground_truth,
        "get_top_categories": top_categories_ground_truth,
        "search_transactions": merchant_spending_ground_truth
    }

    for question in questions:

        question_id = question["id"]
        expected_tool = question["expected_tool"]

        arguments = resolve_month_arguments(
            question.get("arguments", {}),
            df
        )

        try:
            actual_result = actual_functions[expected_tool](
                df, **arguments
            )

            expected_result = ground_truth_functions[expected_tool](
                df, **arguments
            )

            passed = compare_results(
                expected_result,
                actual_result
            )

            results.append({
                "id": question_id,
                "question": question["question"],
                "expected_tool": expected_tool,
                "arguments": arguments,
                "expected_result": expected_result,
                "actual_result": actual_result,
                "passed": passed,
                "error": None
            })

        except Exception as error:

            results.append({
                "id": question_id,
                "question": question["question"],
                "expected_tool": expected_tool,
                "arguments": arguments,
                "expected_result": None,
                "actual_result": None,
                "passed": False,
                "error": str(error)
            })

    return results


# ---------- API Error Classification ----------

def is_api_error(error_message):

    message = str(error_message).lower()

    api_error_indicators = [
        "429",
        "resource_exhausted",
        "quota exceeded",
        "rate limit",
        "503",
        "unavailable",
        "deadline exceeded",
        "504",
        "500 internal",
        "service unavailable"
    ]

    return any(
        indicator in message
        for indicator in api_error_indicators
    )


# ---------- Gemini Tool-Call Evaluation ----------

def run_gemini_tool_evaluation(df, questions):

    results = []

    if not RUN_GEMINI_EVALUATION:

        print(
            "\nGemini evaluation is disabled to protect API quota."
        )

        for question in questions:

            expected_arguments = resolve_month_arguments(
                question.get("arguments", {}),
                df
            )

            results.append({
                "id": question["id"],
                "question": question["question"],
                "expected_tool": question["expected_tool"],
                "expected_arguments": expected_arguments,
                "actual_tools": [],
                "tool_calls": [],
                "model": None,
                "status": "SKIPPED",
                "tool_selection_correct": None,
                "arguments_correct": None,
                "passed": None,
                "error": "Gemini evaluation disabled."
            })

        return results

    for question in questions:

        question_id = question["id"]
        expected_tool = question["expected_tool"]

        expected_arguments = resolve_month_arguments(
            question.get("arguments", {}),
            df
        )

        print(f"Testing Gemini: {question_id}")

        try:
            ai_result = ask_finance_ai(
                df,
                question["question"],
                return_trace=True,
                use_cache=False,
                allow_direct=False  # measure the model, not the shortcut
            )

            tool_calls = ai_result.get("tool_calls", [])

            actual_tools = [
                call["tool_name"]
                for call in tool_calls
            ]

            matching_calls = [
                call for call in tool_calls
                if call["tool_name"] == expected_tool
            ]

            tool_selection_correct = (
                len(tool_calls) > 0
                and len(matching_calls) > 0
            )

            # Check whether the expected tool received
            # exactly the expected arguments.
            arguments_correct = (
                len(matching_calls) == 1
                and compare_results(
                    expected_arguments,
                    matching_calls[0].get("arguments", {})
                )
            )

            # Strict pass:
            # 1. Exactly one tool call.
            # 2. Correct tool.
            # 3. Correct arguments.
            # 4. Tool executed successfully.
            passed = (
                len(tool_calls) == 1
                and matching_calls[0]["tool_name"] == expected_tool
                and arguments_correct
                and matching_calls[0].get("success", False)
            )

            if not tool_calls:
                status = "NO_TOOL_CALL"

            elif passed:
                status = "PASS"

            else:
                status = "INVALID_TOOL_CALL"

            results.append({
                "id": question_id,
                "question": question["question"],
                "expected_tool": expected_tool,
                "expected_arguments": expected_arguments,
                "actual_tools": actual_tools,
                "tool_calls": tool_calls,
                "model": ai_result.get("model"),
                "status": status,
                "tool_selection_correct": tool_selection_correct,
                "arguments_correct": arguments_correct,
                "passed": passed,
                "error": None
            })

        except Exception as error:

            # AIUnavailableError carries raw per-model errors in .details
            error_message = (
                " | ".join(getattr(error, "details", None) or [])
                or str(error)
            )

            status = (
                "API_ERROR"
                if (
                    getattr(error, "kind", None)
                    in ("quota", "busy", "config")
                    or is_api_error(error_message)
                )
                else "MODEL_ERROR"
            )

            results.append({
                "id": question_id,
                "question": question["question"],
                "expected_tool": expected_tool,
                "expected_arguments": expected_arguments,
                "actual_tools": [],
                "tool_calls": [],
                "model": None,
                "status": status,
                "tool_selection_correct": None,
                "arguments_correct": None,
                "passed": None,
                "error": error_message
            })

    return results


# ---------- RAG Evaluation ----------

def run_rag_evaluation(questions):

    results = []

    for question in questions:

        try:
            context = retrieve_context(question["question"])

            retrieved_titles = re.findall(
                r"Source title:\s*(.+)",
                context
            )

            # Remove duplicate titles while preserving order.
            unique_titles = list(dict.fromkeys(retrieved_titles))

            expected_title = question["expected_title"]

            results.append({
                "id": question["id"],
                "question": question["question"],
                "expected_title": expected_title,
                "retrieved_titles": retrieved_titles,
                "unique_retrieved_titles": unique_titles,
                "hit_at_1": (
                    expected_title in unique_titles[:1]
                ),
                "hit_at_3": (
                    expected_title in unique_titles[:3]
                ),
                "error": None
            })

        except Exception as error:

            results.append({
                "id": question["id"],
                "question": question["question"],
                "expected_title": question["expected_title"],
                "retrieved_titles": [],
                "unique_retrieved_titles": [],
                "hit_at_1": False,
                "hit_at_3": False,
                "error": str(error)
            })

    return results


# ---------- Metric Calculation ----------

def calculate_gemini_metrics(results):

    api_errors = sum(
        result["status"] == "API_ERROR"
        for result in results
    )

    model_errors = sum(
        result["status"] == "MODEL_ERROR"
        for result in results
    )

    skipped = sum(
        result["status"] == "SKIPPED"
        for result in results
    )

    evaluated = [
        result for result in results
        if result["status"] in [
            "PASS",
            "NO_TOOL_CALL",
            "INVALID_TOOL_CALL"
        ]
    ]

    evaluated_count = len(evaluated)

    if evaluated_count:

        selection_accuracy = round(
            sum(
                result["tool_selection_correct"]
                for result in evaluated
            ) / evaluated_count * 100,
            2
        )

        argument_accuracy = round(
            sum(
                result["arguments_correct"]
                for result in evaluated
            ) / evaluated_count * 100,
            2
        )

        exact_call_accuracy = round(
            sum(
                result["passed"]
                for result in evaluated
            ) / evaluated_count * 100,
            2
        )

    else:
        selection_accuracy = None
        argument_accuracy = None
        exact_call_accuracy = None

    return {
        "gemini_questions_requested": len(results),
        "gemini_questions_evaluated": evaluated_count,
        "gemini_api_errors": api_errors,
        "gemini_model_errors": model_errors,
        "gemini_skipped": skipped,
        "gemini_tool_selection_accuracy": selection_accuracy,
        "gemini_argument_accuracy": argument_accuracy,
        "gemini_exact_call_accuracy": exact_call_accuracy
    }


# ---------- Main Evaluation Pipeline ----------

def main():

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("\nLoading demo transactions...")

    df = load_evaluation_data()

    print("Transactions loaded:", len(df))

    questions = load_questions()

    # 1. Independent analytics tests
    print("\nRunning analytics evaluation...")

    analytics_results = run_analytics_evaluation(
        df,
        questions["analytics"]
    )

    # 2. Gemini tool selection tests
    print("\nRunning Gemini tool-call evaluation...")

    gemini_results = run_gemini_tool_evaluation(
        df,
        questions["analytics"]
    )

    # 3. RAG retrieval tests
    print("\nRunning RAG evaluation...")

    rag_results = run_rag_evaluation(
        questions["rag"]
    )

    # ---------- Calculate Metrics ----------

    valid_analytics = [
        result for result in analytics_results
        if result["error"] is None
    ]

    numerical_accuracy = calculate_numerical_accuracy([
        {
            "expected_result": result["expected_result"],
            "actual_result": result["actual_result"]
        }
        for result in valid_analytics
    ])

    gemini_metrics = calculate_gemini_metrics(
        gemini_results
    )

    rag_hit_rate_1 = calculate_hit_rate(
        rag_results, k=1
    )

    rag_hit_rate_3 = calculate_hit_rate(
        rag_results, k=3
    )

    metrics = {
        "total_transactions": len(df),

        "analytics_questions": len(analytics_results),
        "analytics_passed": sum(
            result["passed"] for result in analytics_results
        ),
        "numerical_accuracy": numerical_accuracy,

        **gemini_metrics,

        "rag_questions": len(rag_results),
        "rag_hit_rate_at_1": rag_hit_rate_1,
        "rag_hit_rate_at_3": rag_hit_rate_3
    }

    # ---------- Save JSON Results ----------

    output = {
        "metrics": metrics,
        "analytics_results": analytics_results,
        "gemini_tool_results": gemini_results,
        "rag_results": rag_results
    }

    json_path = RESULTS_DIR / "evaluation_results.json"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(
            output,
            file,
            indent=4,
            ensure_ascii=False,
            default=str
        )

    # ---------- Save CSV Results ----------

    csv_rows = []

    for result in analytics_results:

        csv_rows.append({
            "id": result["id"],
            "type": "analytics",
            "question": result["question"],
            "expected": result["expected_tool"],
            "actual": "Python analytics",
            "status": "PASS" if result["passed"] else "FAIL",
            "passed": result["passed"],
            "error": result["error"]
        })

    for result in gemini_results:

        csv_rows.append({
            "id": result["id"],
            "type": "gemini_tool_call",
            "question": result["question"],
            "expected": result["expected_tool"],
            "actual": ", ".join(result["actual_tools"]),
            "status": result["status"],
            "passed": result["passed"],
            "error": result["error"]
        })

    for result in rag_results:

        csv_rows.append({
            "id": result["id"],
            "type": "rag",
            "question": result["question"],
            "expected": result["expected_title"],
            "actual": ", ".join(
                result["unique_retrieved_titles"]
            ),
            "status": "PASS" if result["hit_at_3"] else "FAIL",
            "passed": result["hit_at_3"],
            "error": result["error"]
        })

    csv_path = RESULTS_DIR / "evaluation_results.csv"

    pd.DataFrame(csv_rows).to_csv(
        csv_path,
        index=False
    )

    # ---------- Display Results ----------

    print("\n========== FINPILOT EVALUATION ==========")

    for name, value in metrics.items():
        print(f"{name}: {value}")

    print("\nAnalytics results:")

    for result in analytics_results:
        status = "PASS" if result["passed"] else "FAIL"
        print(f"{result['id']}: {status}")

    print("\nGemini tool-call results:")

    for result in gemini_results:

        print(
            f"{result['id']}: {result['status']} | "
            f"Expected: {result['expected_tool']} | "
            f"Actual: {result['actual_tools']}"
        )

    print("\nRAG results:")

    for result in rag_results:
        status = "PASS" if result["hit_at_3"] else "FAIL"
        print(f"{result['id']}: {status}")

    print("\nResults saved:")
    print(json_path)
    print(csv_path)


if __name__ == "__main__":
    main()
