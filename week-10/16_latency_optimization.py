"""
We'll optimize it using:
- Response caching
- Stage-wise latency tracking
- Automatic API retries
- Reduced unnecessary API calls
Latency is the total time our system takes to return an answer.
Currently, our average latency is 6.20 seconds.
"""
import importlib.util
import time
import random
from pathlib import Path

from google.genai import errors

BASE_DIR = Path(__file__).resolve().parent

# Configuration
MAX_RETRIES = 3
BASE_DELAY = 2

response_cache = {}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dynamic = load_module(
    "dynamic",
    BASE_DIR / "12_dynamic_retrieval.py"
)

detector = load_module(
    "detector",
    BASE_DIR / "10_hallucination_detection.py"
)

tracker = detector.tracker


# Automatic API retry
def retry_api(func, *args):
    for attempt in range(MAX_RETRIES):
        try:
            return func(*args)
        except errors.APIError as e:
            if e.code not in (429, 500, 502, 503, 504):
                raise
            if attempt == MAX_RETRIES - 1:
                raise
            delay = BASE_DELAY * (2 ** attempt)
            delay += random.uniform(0, 1)

            print(
                f"API busy. Retrying in {delay:.2f}s..."
            )
            time.sleep(delay)
# Normalize question for caching
def normalize_question(question):
    return " ".join(question.lower().split())
# Main optimized pipeline
def optimized_rag(question):
    start = time.perf_counter()
    tracker.reset_usage()
    cache_key = normalize_question(question)

    # 1. Check response cache
    if cache_key in response_cache:

        print("\nCache: HIT")

        answer = response_cache[cache_key]

        elapsed = time.perf_counter() - start

        print("Answer:", answer)
        print(f"Total Latency: {elapsed:.4f}s")
        print("Gemini API Calls: 0")

        return answer

    print("\nCache: MISS")

    # 2. Retrieval
    retrieval_start = time.perf_counter()
    chunks = dynamic.dynamic_retrieve(question)
    retrieval_time = (
        time.perf_counter() - retrieval_start
    )

    if not chunks:
        print("No relevant chunks found.")
        return None

    # Build context
    context = "\n\n".join(
        f"Source: {chunk['metadata'].get('source')}\n"
        f"Page: {chunk['metadata'].get('page_number')}\n"
        f"Content: {chunk['document']}"
        for chunk in chunks
    )

    # 3. Answer generation
    generation_start = time.perf_counter()
    answer = retry_api(
        detector.generate_answer,
        question,
        context
    )

    generation_time = (
        time.perf_counter() - generation_start
    )

    # 4. Answer verification
    verification_start = time.perf_counter()

    verification = retry_api(
        detector.verify_answer,
        question,
        answer,
        context
    )

    verification_time = (
        time.perf_counter() - verification_start
    )

    verdict = verification.get("verdict", "UNKNOWN")

    # Cache only supported answers
    if verdict.upper() == "SUPPORTED":
        response_cache[cache_key] = answer

    total_time = time.perf_counter() - start

    print("\nGenerated Answer:", answer)
    print("Verification:", verdict)

    print("\n--- Latency Report ---")

    print(f"Retrieval:    {retrieval_time:.2f}s")
    print(f"Generation:   {generation_time:.2f}s")
    print(f"Verification: {verification_time:.2f}s")
    print(f"Total:        {total_time:.2f}s")

    tracker.print_usage_report()

    return answer


if __name__ == "__main__":

    print("Latency Optimized RAG")

    while True:
        question = input("\nEnter question: ")
        if question.lower()in("exit","stop"):
            break
        try:
            optimized_rag(question)
        except Exception as e:
            print("Pipeline Error:", e)