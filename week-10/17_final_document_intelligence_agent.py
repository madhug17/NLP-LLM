"""
User Question
      ↓
Check Response Cache
      ├── HIT → Return Cached Answer
      │
      └── MISS
           ↓
      Dynamic Retrieval
           ↓
      Context Building
           ↓
      Gemini Answer Generation
           ↓
      Citation Generation
           ↓
      Hallucination Verification
           ↓
      Supported?
      ├── No → Retry with more context
      └── Yes → Save in Cache
                   ↓
              Final Answer
                   ↓
         Token & Latency Report
"""
import importlib.util
import json
import os
import time
from pathlib import Path
from google import genai
from google.genai import types
BASE_DIR = Path(__file__).resolve().parent
MODEL_NAME = "gemini-3.5-flash-lite"
client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"]
)


# Load existing modules
def load_module(name, path):
    spec = importlib.util.spec_from_file_location(
        name, path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
pipeline = load_module(
    "pipeline",
    BASE_DIR / "16_latency_optimization.py"
)

dynamic = pipeline.dynamic
detector = pipeline.detector
tracker = pipeline.tracker
task_cache = {}


# 1. Task Router
def route_task(question):
    prompt = f"""
Classify the user's request into exactly one task.

Tasks:
- QA: Answer a factual question.
- SUMMARY: Summarize a specific topic.
- EXTRACT: Extract names, places or information.
- COMPARE: Compare two or more entities.

User request:
{question}

Return JSON:
{{"task": "QA"}}
"""

    response = pipeline.retry_api(
        lambda: client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0
            )
        )
    )

    tracker.track_usage("Task Routing", response)
    result = json.loads(response.text)
    task = result["task"].upper()
    if task not in ("QA", "SUMMARY", "EXTRACT", "COMPARE"):
        task = "QA"
    return task


# 2. Specialized document processing
def process_document_task(question, task):
    chunks = dynamic.dynamic_retrieve(question)
    if not chunks:
        return "No relevant information found."

    context = "\n\n".join(
        f"Source: {chunk['metadata'].get('source')}\n"
        f"Page: {chunk['metadata'].get('page_number')}\n"
        f"Content: {chunk['document']}"
        for chunk in chunks
    )

    instructions = {
        "SUMMARY": (
            "Summarize the requested topic using "
            "the retrieved context."
        ),
        "EXTRACT": (
            "Extract the requested information as "
            "a structured list."
        ),
        "COMPARE": (
            "Compare the requested entities using "
            "only evidence in the context."
        )
    }

    prompt = f"""
Task: {instructions[task]}

User request:
{question}

Document context:
{context}

Use only the provided document context.
Include source names and page numbers.
If information is missing, say so.
Do not invent information.
"""

    response = pipeline.retry_api(
        lambda: client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0
            )
        )
    )

    tracker.track_usage(task, response)

    answer = response.text

    # Verify generated answer
    verification = pipeline.retry_api(
        detector.verify_answer,
        question,
        answer,
        context
    )

    verdict = verification.get(
        "verdict", "UNKNOWN"
    ).upper()

    print("Verification:", verdict)

    if verdict != "SUPPORTED":
        return (
            "The retrieved context could not fully "
            "support this answer."
        )

    return answer


# 3. Main intelligence agent
def document_agent(question):

    start = time.perf_counter()

    tracker.reset_usage()

    key = pipeline.normalize_question(question)

    # Check cache before making API calls
    if key in task_cache:

        print("\nCache: HIT")
        print("Answer:", task_cache[key])
        print("Gemini API Calls: 0")

        return task_cache[key]

    print("\nCache: MISS")

    # Automatically select the task
    task = route_task(question)

    print("Selected Task:", task)

    if task == "QA":

        answer = pipeline.optimized_rag(question)

        # File 16 caches only supported answers
        if pipeline.normalize_question(question) in pipeline.response_cache:
            task_cache[key] = answer

    else:

        answer = process_document_task(question, task)

        # Do not cache unverified responses
        # Verification is handled inside the task function.

    elapsed = time.perf_counter() - start

    print("\nFinal Answer:", answer)
    print(f"Total Latency: {elapsed:.2f}s")

    tracker.print_usage_report()

    return answer


# 4. Interactive agent
if __name__ == "__main__":

    print("Document Intelligence Agent")
    print("Type 'exit' to stop.")

    while True:

        question = input("\nEnter request: ").strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        try:
            document_agent(question)

        except Exception as e:
            print("Agent Error:", e)