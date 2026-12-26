"""
User Question
      ↓
Retrieve 5 chunks
      ↓
Generate answer
      ↓
Verify answer against context
      ↓
  Is it supported?
     /        |
   YES         NO
    ↓           ↓
Show answer   Retrieve again
+ evidence       ↓
             Retry verification
                  ↓
          Still unsupported?
                  ↓
          Say insufficient evidence
"""
from pathlib import Path
import importlib.util
import os
import json
from google import genai
BASE_DIR = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "detecto",
    BASE_DIR / "10_hallucination_detection.py"
)
detector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(detector)
MAX_ATTEMPTS = 2
def run_rag(quesion):
    for attempt in range(1,MAX_ATTEMPTS+1):
        print(f"\nAttempt: {attempt}")
        top_k = 5 if attempt == 1 else 10
        results = detector.retrieval.retrieve(
            quesion,
            top_k=top_k
        )
        context = ""
        for i in range(len(results["ids"][0])):

            metadata = results["metadatas"][0][i]
            text = results["documents"][0][i]

            context += f"""
            Source: {metadata["source"]}
            Page: {metadata["page_number"]}
            Content: {text}

            """
        answer = detector.generate_answer(
            quesion,
            context
        )
        verification = detector.verify_answer(
            quesion,
            answer,
            context
        )
        print("Verdict:", verification["verdict"])
        if verification["verdict"] == "SUPPORTED":
            return answer,verification
        print("Insufficient support. Retrying...")
    return(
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
            print("\nVerdict:", verification.get("verdict", "Verified"))
            print("Evidence:", verification.get("evidence"))
            print("Source:", verification.get("source"))
            print("Page:", verification.get("page"))
