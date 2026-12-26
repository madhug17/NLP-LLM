"""
User Question
      ↓
ChromaDB retrieves chunks
      ↓
Gemini generates answer
      ↓
Gemini verifies the answer  ← NEW
      ↓
Supported or Unsupported?
      ↓
Display answer + evidence

"""

import os
import json
import importlib.util
from pathlib import Path
from google import genai

BASE_DIR = Path(__file__).resolve().parent


# Load the token tracker
tracker_spec = importlib.util.spec_from_file_location(
    "tracker",
    BASE_DIR / "15_token_cost_tracking.py"
)
tracker = importlib.util.module_from_spec(tracker_spec)
tracker_spec.loader.exec_module(tracker)


# Load ChromaDB retrieval
spec = importlib.util.spec_from_file_location(
    "retrieval",
    BASE_DIR / "07_metadata_retrieval.py"
)
retrieval = importlib.util.module_from_spec(spec)
spec.loader.exec_module(retrieval)


client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"]
)

MODEL_NAME = "gemini-3.5-flash-lite"


def generate_answer(question, context):
    prompt = f"""
    Answer the question using only the provided context.

    Rules:
    - Do not invent information.
    - Include source and page number.
    - If information is unavailable, say so.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    results = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    # Track generation tokens
    tracker.track_usage("Generation", results)

    return results.text or ""


def verify_answer(question, answer, context):
    prompt = f"""
    You are an answer verification system.

    Check whether the answer is fully supported
    by the provided document context.

    Rules:
    - Use only the provided context.
    - Do not use external knowledge.
    - Check every factual claim.
    - If any claim is unsupported, mark it unsupported.
    - Copy an exact supporting quote from the context.
    - Include the source and page number of the quote.

    Return JSON in this format:

    {{
        "verdict": "SUPPORTED or UNSUPPORTED",
        "reason": "Explanation",
        "evidence": "Exact quote from context",
        "source": "PDF filename",
        "page": 0
    }}

    Question:
    {question}

    Answer:
    {answer}

    Context:
    {context}
    """

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config={
            "response_mime_type": "application/json"
        }
    )

    # Track verification tokens
    tracker.track_usage("Verification", response)

    return json.loads(response.text)


def run_rag(question):
    results = retrieval.retrieve(question, top_k=5)

    context = ""

    for i in range(len(results["ids"][0])):
        metadata = results["metadatas"][0][i]
        text = results["documents"][0][i]

        context += f"""
        Source: {metadata["source"]}
        Page: {metadata["page_number"]}
        Content: {text}

        """

    answer = generate_answer(question, context)

    verification = verify_answer(
        question,
        answer,
        context
    )

    return answer, verification


if __name__ == "__main__":
    while True:
        question = input("\nEnter question: ")

        if question.lower() in ("exit", "stop"):
            break

        # Start a fresh report for each question
        tracker.reset_usage()

        answer, verification = run_rag(question)

        print("\nGenerated Answer:")
        print(answer)

        print("\nVerification:")
        print(verification["verdict"])

        print("\nReason:")
        print(verification["reason"])

        tracker.print_usage_report()
