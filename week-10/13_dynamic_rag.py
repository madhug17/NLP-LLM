"""
User Question
      |
      v
Retrieve 50 Candidate Chunks
      |
      v
Calculate Similarity
      |
      v
Filter (Threshold = 0.60)
      |
      v
Select Maximum 10 Chunks
      |
      v
Gemini Generates Answer
      |
      v
Hallucination Verification
      |
      +---- SUPPORTED --> Return Answer
      |
      +---- UNSUPPORTED --> Reject Answer
"""

from pathlib import Path
import importlib.util

BASE_DIR = Path(__file__).resolve().parent

MAX_ATTEMPTS = 2


# Load existing Python modules
def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(
        name,
        BASE_DIR / filename
    )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


# Load hallucination detection
detector = load_module(
    "detector",
    "10_hallucination_detection.py"
)

# Load dynamic retrieval
dynamic = load_module(
    "dynamic",
    "12_dynamic_retrieval.py"
)


def run_rag(question):

    for attempt in range(1, MAX_ATTEMPTS + 1):

        print(f"\nAttempt: {attempt}")

        # Broaden retrieval on retry
        dynamic.CANDIDATE_K = 50 if attempt == 1 else 100

        # Retrieve and filter chunks
        chunks = dynamic.dynamic_retrieve(question)

        print(f"\nSelected chunks: {len(chunks)}")

        if not chunks:
            print("No relevant chunks found.")
            continue

        # Build context
        context = ""

        for i, chunk in enumerate(chunks, 1):

            metadata = chunk["metadata"]
            text = chunk["document"]

            context += f"""
            Chunk: {i}
            Source: {metadata["source"]}
            Page: {metadata["page_number"]}
            Content: {text}

            """

        # Generate answer
        answer = detector.generate_answer(
            question,
            context
        )

        # Verify answer
        verification = detector.verify_answer(
            question,
            answer,
            context
        )

        print("Verdict:", verification["verdict"])

        if verification["verdict"] == "SUPPORTED":
            return answer, verification

        print("Insufficient support. Retrying...")

    return (
        "I could not find sufficient evidence in the PDF.",
        None
    )


if __name__ == "__main__":

    while True:

        question = input("\nEnter question: ")

        if question.lower() in ("exit", "stop"):
            break

        answer, verification = run_rag(question)

        print("\nFinal Answer:")
        print(answer)

        if verification:

            print("\nVerdict:", verification.get("verdict"))
            print("Evidence:", verification.get("evidence"))
            print("Source:", verification.get("source"))
            print("Page:", verification.get("page"))