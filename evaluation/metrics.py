
def compare_results(expected, actual, tolerance=0.01):
    """Compare expected and actual results, including nested dictionaries."""

    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return False

        if expected.keys() != actual.keys():
            return False

        return all(
            compare_results(expected[key], actual[key], tolerance)
            for key in expected
        )

    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        if not isinstance(actual, (int, float)):
            return False

        return abs(expected - actual) <= tolerance

    if isinstance(expected, str) and isinstance(actual, str):
        return expected.strip().lower() == actual.strip().lower()

    return expected == actual


def calculate_tool_accuracy(results):
    """Calculate the percentage of correct tool selections."""

    if not results:
        return 0.0

    correct = sum(
        result.get("expected_tool") == result.get("actual_tool")
        for result in results
    )

    return round((correct / len(results)) * 100, 2)


def calculate_numerical_accuracy(results):
    """Calculate the percentage of correct numerical results."""

    if not results:
        return 0.0

    correct = sum(
        compare_results(
            result.get("expected_result"),
            result.get("actual_result")
        )
        for result in results
    )

    return round((correct / len(results)) * 100, 2)


def calculate_hit_rate(results, k=3):
    """Calculate RAG Hit Rate@K using retrieved document titles."""

    if not results:
        return 0.0

    hits = 0

    for result in results:
        expected_title = result.get("expected_title")
        retrieved_titles = result.get("retrieved_titles", [])

        if expected_title and expected_title in retrieved_titles[:k]:
            hits += 1

    return round((hits / len(results)) * 100, 2)


def calculate_metrics(analytics_results, rag_results):
    """Return all evaluation metrics."""

    return {
        "tool_call_accuracy": calculate_tool_accuracy(analytics_results),
        "numerical_accuracy": calculate_numerical_accuracy(analytics_results),
        "rag_hit_rate_at_1": calculate_hit_rate(rag_results, k=1),
        "rag_hit_rate_at_3": calculate_hit_rate(rag_results, k=3),
    }
