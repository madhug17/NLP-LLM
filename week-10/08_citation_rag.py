"""
Generate answers with page citations
Until now, our system retrieves relevant chunks from ChromaDB. Now we'll send those chunks to Gemini and generate an answer with the source page number.

User Question
      ↓
MiniLM Embedding
      ↓
ChromaDB Retrieval
      ↓
Text + Page Number + Source
      ↓
Gemini
      ↓
Answer + Page Citation

"""

from pathlib import Path
import importlib.util
import os
from google import genai

BASE_DIR = Path(__file__).resolve().parent

# Import previous retrieval file
spec = importlib.util.spec_from_file_location(
    "retrieval",
    BASE_DIR / "07_metadata_retrieval.py"
)

retrieval = importlib.util.module_from_spec(spec)
spec.loader.exec_module(retrieval)

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

MODEL_NAME = "gemini-3.5-flash-lite"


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
    - Include the source and page number for each answer.
    - Use only page numbers provided in the context.
    - If the answer is not in the context, clearly say so.
    - Do not invent information or citations.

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

    return response.text


if __name__ == "__main__":

    while True:
        question = input("\nEnter question: ")

        if question.lower() == "exit":
            break

        answer = generate_answer(question)

        print("\nAnswer:")
        print(answer)
