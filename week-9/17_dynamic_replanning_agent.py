import json
import importlib.util

from pathlib import Path


# ==========================================
# 1. Import Previous Agent
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

spec = importlib.util.spec_from_file_location(
    "multi_step_agent",
    BASE_DIR / "16_multi_step_agent.py"
)

agent = importlib.util.module_from_spec(spec)

spec.loader.exec_module(agent)

# ==========================================
# 2. Configuration
# ==========================================

MAX_REPLANS = 3

# True: Gemini also checks answer completeness.
# False: Only review when Python detects a problem.

SEMANTIC_REVIEW = False


# ==========================================
# 3. Python Result Validation
# ==========================================

def validate_results(tasks, results, failed):

    problems = []

    for task_id in failed:

        problems.append(
            f"Task {task_id} failed"
        )

    for task in tasks:

        task_id = task["id"]

        if task_id not in results:

            problems.append(
                f"Task {task_id} has no result"
            )

            continue

        result = results[task_id]

        if result is None:

            problems.append(
                f"Task {task_id} returned None"
            )

        elif isinstance(result, str):

            if not result.strip():

                problems.append(
                    f"Task {task_id} returned empty text"
                )

    return problems


# ==========================================
# 4. Gemini Reviewer and Replanner
# ==========================================

def review_and_replan(
    question,
    tasks,
    results,
    problems
):

    prompt = f"""
You are an agent result reviewer.

Review the original question and the
results obtained from previous tasks.

Original question:
{question}

Previous tasks:
{json.dumps(tasks, indent=2)}

Previous results:
{json.dumps(results, indent=2)}

Detected problems:
{json.dumps(problems, indent=2)}

Available tools:

1. search_ramayana
   Search the Ramayana knowledge base.

2. local_llm
   Generate an answer using previous results.

3. calculator
   Perform mathematical calculations.

Decisions:

FINISH:
The results contain enough information.

REPLAN:
Additional tasks are required.

STOP:
The question cannot be answered using
the available information and tools.

Rules:
- Preserve successful results.
- Create only necessary new tasks.
- Do not invent facts.
- Use unique task IDs not used before.
- Dependencies can reference previous tasks.
- If searching again, improve the search query.
- Maximum 5 new tasks.

Return JSON only:

{{
    "decision": "REPLAN",
    "reason": "Explanation",
    "tasks": [
        {{
            "id": 10,
            "tool": "search_ramayana",
            "task": "Search description",
            "depends_on": []
        }}
    ]
}}

For FINISH or STOP, return an empty tasks list.
"""

    return agent.ask_gemini(
        prompt,
        json_output=True
    )


# ==========================================
# 5. Execute New Tasks
# ==========================================

def execute_new_tasks(
    tasks,
    results,
    failed
):

    pending = tasks.copy()

    allowed_tools = {
        "search_ramayana",
        "local_llm",
        "calculator"
    }

    while pending:

        progress = False

        for task in pending[:]:

            task_id = task["id"]

            dependencies = task.get(
                "depends_on", []
            )

            # Skip invalid tools

            if task["tool"] not in allowed_tools:

                print("Invalid tool:", task["tool"])

                failed.add(task_id)

                pending.remove(task)

                progress = True

                continue

            # Skip failed dependencies

            if any(
                dep in failed
                for dep in dependencies
            ):

                print(
                    f"Task {task_id} skipped"
                )

                failed.add(task_id)

                pending.remove(task)

                progress = True

                continue

            # Execute when dependencies are ready

            if all(
                dep in results
                for dep in dependencies
            ):

                print("\n" + "=" * 50)

                print("Executing Task:", task_id)

                print("Tool:", task["tool"])

                print("Task:", task["task"])

                try:

                    result = agent.execute_task(
                        task,
                        results
                    )

                    results[task_id] = result

                    print("\nResult:")

                    print(str(result)[:1000])

                except Exception as e:

                    print("Task failed:", e)

                    failed.add(task_id)

                pending.remove(task)

                progress = True

        # Prevent infinite dependency loops

        if not progress:

            for task in pending:

                failed.add(task["id"])

                print(
                    "Unresolved dependency:",
                    task["id"]
                )

            break


# ==========================================
# 6. Dynamic Replanning Agent
# ==========================================

def dynamic_agent(question):

    results = {}

    failed = set()

    all_tasks = []

    replan_count = 0

    # Initial plan from File 16

    print("\nGenerating initial plan...")

    tasks = agent.create_plan(question)

    while True:

        # Prevent duplicate task IDs

        used_ids = {
            task["id"]
            for task in all_tasks
        }

        new_ids = [
            task["id"]
            for task in tasks
        ]

        if (
            len(new_ids) != len(set(new_ids))
            or used_ids.intersection(new_ids)
        ):

            print("Duplicate task IDs. Stopping.")

            break

        print("\n========== CURRENT PLAN ==========")

        print(json.dumps(tasks, indent=2))

        all_tasks.extend(tasks)

        # Execute current plan

        execute_new_tasks(
            tasks,
            results,
            failed
        )

        # Check results using Python

        problems = validate_results(
            all_tasks,
            results,
            failed
        )

        print("\n========== VALIDATION ==========")

        if problems:

            print("Problems detected:")

            for problem in problems:

                print("-", problem)

        else:

            print("Basic checks passed.")

        # Skip Gemini review when not needed

        if not problems and not SEMANTIC_REVIEW:

            print("Skipping Gemini review.")

            break

        # Stop after maximum replans

        if replan_count >= MAX_REPLANS:

            print("Maximum replans reached.")

            break

        # Gemini reviews results

        print("\nGemini reviewing results...")

        review = review_and_replan(
            question,
            all_tasks,
            results,
            problems
        )

        decision = review.get("decision")

        print("\nDecision:", decision)

        print("Reason:", review.get("reason"))

        if decision == "FINISH":

            break

        elif decision == "STOP":

            break

        elif decision == "REPLAN":

            tasks = review.get("tasks", [])

            if not tasks or len(tasks) > 5:

                print("Invalid revised plan.")

                break

            replan_count += 1

            print(
                f"\nReplan attempt: "
                f"{replan_count}/{MAX_REPLANS}"
            )

        else:

            print("Invalid decision.")

            break

    # Generate final answer using File 16

    print("\nGenerating final answer...")

    answer = agent.generate_final_answer(
        question,
        all_tasks,
        results,
        failed
    )

    print("\nTotal replans:", replan_count)

    return answer


# ==========================================
# 7. Interactive Loop
# ==========================================

if __name__ == "__main__":

    while True:
        question = input(
            "\nAsk a question: "
        ).strip()
        if question.lower() in ["exit", "quit"]:

            break

        if not question:

            continue

        try:

            answer = dynamic_agent(question)

            print("\n========== FINAL ANSWER ==========")

            print(answer)

        except Exception as e:

            print("Agent error:", e)