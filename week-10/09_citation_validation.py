"""
User Question
      ↓
ChromaDB Retrieval
      ↓
Gemini Answer Generation
      ↓
Citation Validation  ← NEW
      ↓
Final Answer

What will we validate?
- Is the cited page among the retrieved pages?
- Is the source filename correct?
- Does the cited text actually support the answer?
The main goal is to reduce hallucinated citations and make our RAG system more reliable.
"""
from pathlib import Path
import importlib.util
import os
import re
from google import genai

BASE_DIR = Path(__file__).resolve().parent

# Import retrieval module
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


# Step 1: Validate citations
def validate_citations(answer, results):

    valid_citations = {
        (meta["source"], int(meta["page_number"]))
        for meta in results["metadatas"][0]
    }

    # Expected format: [Source: ramayana.pdf, Page: 25]
    pattern = r"\[Source:\s*([^,\]]+),\s*Page:\s*(\d+)\s*\]"

    citations = re.findall(pattern, answer)

    if not citations:
        print("\nNo properly formatted citations found.")
        return False

    all_valid = True

    print("\nCitation Validation:")

    for source, page in citations:

        citation = (source.strip(), int(page))

        if citation in valid_citations:
            print(f"VALID: {source}, Page {page}")

        else:
            print(f"INVALID: {source}, Page {page}")
            all_valid = False

    return all_valid


# Step 2: Generate answer
def generate_answer(question):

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

    prompt = f"""
    Answer the question using only the provided context.

    Rules:
    - Do not invent information.
    - Cite sources using exactly this format:
      [Source: filename.pdf, Page: 25]
    - Use only source and page numbers from the context.
    - If the answer is unavailable, say so.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    answer = response.text or ""

    # Step 3: Validate generated citations
    is_valid = validate_citations(answer, results)

    return answer, is_valid


if __name__ == "__main__":

    while True:

        question = input("\nEnter question: ")

        if question.lower() == "exit":
            break

        answer, is_valid = generate_answer(question)

        print("\nAnswer:")
        print(answer)

        if is_valid:
            print("\nCitation check passed.")
        else:
            print("\nWarning: Citation check failed.")