import json
import time
import re
import importlib.util
from pathlib import Path


# ==========================================
# 1. Import Existing Router Agent
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

spec = importlib.util.spec_from_file_location(
    "router_agent",
    BASE_DIR / "23_router_agent.py"
)

router = importlib.util.module_from_spec(spec)

spec.loader.exec_module(router)


# ==========================================
# 2. Evaluation Dataset
# ==========================================

test_cases = [
    {
        "question": "Who is Rama's father?",
        "expected_route": "retrieval",
        "expected_answer": "Dasharatha"
    },
    {
        "question": "Who is Rama's wife?",
        "expected_route": "retrieval",
        "expected_answer": "Sita"
    },
    {
        "question": "What is 25 multiplied by 4?",
        "expected_route": "calculator",
        "expected_answer": "100"
    },
    {
        "question": "What is 10 plus 5?",
        "expected_route": "calculator",
        "expected_answer": "15"
    },
    {
        "question": "Explain machine learning.",
        "expected_route": "general",
        "expected_answer": "learning"
    }
]


# ==========================================
# 3. Answer Verification
# ==========================================

def check_answer(actual, expected):

    actual = str(actual).lower()
    expected = str(expected).lower()

    # Normalize common Ramayana spellings
    actual = actual.replace("ā", "a")
    actual = actual.replace("ī", "i")
    actual = actual.replace("ç", "s")

    if expected.isdigit():
        numbers = re.findall(r"\d+(?:\.\d+)?", actual)

        return any(
            float(n) == float(expected)
            for n in numbers
        )

    return expected in actual


# ==========================================
# 4. Evaluate Single Test Case
# ==========================================

def evaluate_case(test_case):
    question = test_case["question"]
    print("\n" + "=" * 50)
    print("Question:", question)

    start_time = time.perf_counter()

    try:
        result = router.coordinator_agent(question) # using the gemini model 

        actual_route = result["selected_route"]
        actual_answer = result["answer"]

        route_correct = (
            actual_route == test_case["expected_route"]
        )

        answer_correct = check_answer(
            actual_answer,
            test_case["expected_answer"]
        )

        execution_time = time.perf_counter() - start_time

        return {
            "question": question,
            "expected_route": test_case["expected_route"],
            "actual_route": actual_route,
            "route_correct": route_correct,
            "expected_answer": test_case["expected_answer"],
            "actual_answer": actual_answer,
            "answer_correct": answer_correct,
            "task_success": route_correct and answer_correct,
            "execution_time": round(execution_time, 2)
        }

    except Exception as e:

        return {
            "question": question,
            "route_correct": False,
            "answer_correct": False,
            "task_success": False,
            "error": str(e),
            "execution_time": round(
                time.perf_counter() - start_time, 2
            )
        }


# ==========================================
# 5. Evaluate All Test Cases
# ==========================================

def evaluate_agent():

    results = []

    for test_case in test_cases:

        result = evaluate_case(test_case)

        results.append(result)

        print(json.dumps(
            result,
            indent=4,
            ensure_ascii=False
        ))

    return results


# ==========================================
# 6. Calculate Metrics
# ==========================================

def calculate_metrics(results):

    total = len(results)

    correct_routes = sum(
        r["route_correct"] for r in results
    )

    correct_answers = sum(
        r["answer_correct"] for r in results
    )

    successful_tasks = sum(
        r["task_success"] for r in results
    )

    total_time = sum(
        r["execution_time"] for r in results
    )

    return {
        "total_questions": total,

        "routing_accuracy": round(
            correct_routes / total * 100, 2
        ),

        "answer_accuracy": round(
            correct_answers / total * 100, 2
        ),

        "task_success_rate": round(
            successful_tasks / total * 100, 2
        ),

        "average_execution_time": round(
            total_time / total, 2
        )
    }


# ==========================================
# 7. Save Evaluation Report
# ==========================================

def save_report(results, metrics):

    report = {
        "metrics": metrics,
        "test_results": results
    }

    report_path = BASE_DIR / "evaluation_report.json"

    with open(
        report_path, "w", encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nReport saved:", report_path)


# ==========================================
# 8. Main
# ==========================================

if __name__ == "__main__":

    results = evaluate_agent()

    metrics = calculate_metrics(results)

    print("\n========== Evaluation Summary ==========")

    print(json.dumps(metrics, indent=4))

    save_report(results, metrics)