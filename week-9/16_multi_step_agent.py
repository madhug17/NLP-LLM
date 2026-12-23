import os
import sys
import json
import operator
import importlib.util

from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer
from google import genai
from google.genai import types

BASE_DIR = Path(__file__).resolve().parent
WEEK5_PATH = BASE_DIR.parent / "week-5"
WEEK8_PATH = BASE_DIR.parent / "week-8"

CHROMA_PATH = WEEK5_PATH / "chroma_db"
COLLECTION_NAME = "ramayana_chunks"
MODEL_NAME = "gemini-3.5-flash-lite"

MAX_TASKS = 8

client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"]
)

print("Loading embedding model...")
embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

print("Loading ChromaDB...")

chroma_client = chromadb.PersistentClient(
    path=str(CHROMA_PATH)
)

collection = chroma_client.get_collection(
    name=COLLECTION_NAME
)

print("Loading local Mini-GPT...")
sys.path.insert(0, str(WEEK8_PATH))
spec = importlib.util.spec_from_file_location(
    "local_ramayana",
    WEEK8_PATH / "01_local_ramayana.py"
)
local_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(local_module)
generate_text = local_module.generate_text


def ask_gemini(prompt, json_output=False):

    config = types.GenerateContentConfig(
        temperature=0,
        response_mime_type=(
            "application/json"
            if json_output
            else "text/plain"
        )
    )

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=config
    )

    if not response.text:
        raise ValueError("Empty Gemini response")

    if json_output:
        return json.loads(response.text)

    return response.text.strip()


def search_ramayana(query):

    query_embedding = embedding_model.encode(
        query
    ).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(3, collection.count())
    )

    documents = results["documents"][0]

    return "\n\n".join(documents)


def local_llm(question, context):

    prompt = f"""
Answer the question using the context.

Context:
{context}

Question:
{question}

Answer:
"""

    return generate_text(prompt)


OPERATIONS = {
    "add": operator.add,
    "subtract": operator.sub,
    "multiply": operator.mul,
    "divide": operator.truediv
}


def calculator(a, b, operation):

    if operation not in OPERATIONS:
        raise ValueError("Invalid operation")

    return OPERATIONS[operation](
        float(a),
        float(b)
    )


def create_plan(question):

    prompt = f"""
You are a task planning agent.

Break the user's question into smaller tasks.

Available tools:

1. search_ramayana
   Search the Ramayana knowledge base.

2. local_llm
   Answer or analyze using previous task results.

3. calculator
   Perform mathematical calculations.

Rules:
- Generate tasks dynamically.
- Use only the available tools.
- Use unique integer task IDs.
- depends_on contains IDs of required earlier tasks.
- If a task requires another task's result,
  add its ID to depends_on.
- Do not invent facts or results.
- Maximum {MAX_TASKS} tasks.

Return JSON only in this format:

{{
    "tasks": [
        {{
            "id": 1,
            "tool": "search_ramayana",
            "task": "Description of task",
            "depends_on": []
        }}
    ]
}}

User question:
{question}
"""

    plan = ask_gemini(prompt, json_output=True)

    tasks = plan.get("tasks", [])

    if not tasks or len(tasks) > MAX_TASKS:
        raise ValueError("Invalid number of tasks")

    ids = [task["id"] for task in tasks]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate task IDs")

    return tasks


def execute_task(task, results):

    tool = task["tool"]

    description = task["task"]

    dependencies = task.get("depends_on", [])

    context = {}

    for dep_id in dependencies:

        context[dep_id] = results[dep_id]

    context_text = json.dumps(
        context,
        indent=2
    )

    if tool == "search_ramayana":

        query = description

        if dependencies:

            query = ask_gemini(f"""
Rewrite the task as a standalone search query.

Task:
{description}

Previous results:
{context_text}

Return only the search query.
""")

        return search_ramayana(query)

    elif tool == "local_llm":

        return local_llm(
            description,
            context_text
        )

    elif tool == "calculator":

        prompt = f"""
Convert the calculation into calculator arguments.

Task:
{description}

Previous results:
{context_text}

Allowed operations:
add, subtract, multiply, divide

Return JSON only:

{{
    "a": 0,
    "b": 0,
    "operation": "multiply"
}}

Use the actual numbers from the task
and previous results. Do not invent numbers.
"""

        args = ask_gemini(
            prompt,
            json_output=True
        )

        return calculator(
            args["a"],
            args["b"],
            args["operation"]
        )

    else:

        raise ValueError(
            f"Unknown tool: {tool}"
        )


def execute_plan(tasks):

    results = {}

    pending = tasks.copy()

    failed = set()

    while pending:

        progress = False

        for task in pending[:]:

            task_id = task["id"]

            dependencies = task.get(
                "depends_on", []
            )

            if any(
                dep in failed
                for dep in dependencies
            ):

                print(f"\nTask {task_id} skipped")

                failed.add(task_id)

                pending.remove(task)

                progress = True

                continue

            if all(
                dep in results
                for dep in dependencies
            ):

                print("\n" + "=" * 50)

                print(f"Executing Task {task_id}")

                print("Tool:", task["tool"])

                print("Task:", task["task"])

                try:

                    result = execute_task(
                        task,
                        results
                    )

                    results[task_id] = result

                    print("\nTask Result:")

                    print(str(result)[:1000])

                except Exception as e:

                    print("Task failed:", e)

                    failed.add(task_id)

                pending.remove(task)

                progress = True

        if not progress:

            print(
                "Unresolved dependencies:",
                [t["id"] for t in pending]
            )

            break

    return results, failed


def generate_final_answer(
    question,
    tasks,
    results,
    failed
):

    prompt = f"""
Answer the user's question using
the completed task results.

User question:
{question}

Task plan:
{json.dumps(tasks, indent=2)}

Task results:
{json.dumps(results, indent=2)}

Failed task IDs:
{list(failed)}

Rules:
- Use only supported information.
- Combine the relevant results.
- Do not invent missing facts.
- Mention if a required task failed.
- Give a clear final answer.
"""

    return ask_gemini(prompt)


def multi_step_agent(question):

    print("\nGenerating plan...")

    tasks = create_plan(question)

    print("\n========== GENERATED PLAN ==========")

    print(json.dumps(tasks, indent=2))

    results, failed = execute_plan(tasks)

    print("\nGenerating final answer...")

    answer = generate_final_answer(
        question,
        tasks,
        results,
        failed
    )

    return answer



if __name__ == "__main__":

    while True:

        question = input(
            "\nAsk a question: "
        ).strip()

        if question.lower() in [
            "exit",
            "quit"
        ]:
            break

        if not question:
            continue

        try:

            answer = multi_step_agent(
                question
            )

            print("\n========== FINAL ANSWER ==========")

            print(answer)

        except Exception as e:

            print("Agent error:", e)
