import json
import time
from pathlib import Path

import chromadb
from google import genai
from sentence_transformers import SentenceTransformer
import os


MODEL_NAME = "gemini-3.5-flash-lite"
MAX_REVISIONS = 2
TOP_K = 5

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR.parent / "week-5" / "chroma_db"

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("GEMINI_API_KEY is missing")

client = genai.Client(api_key=API_KEY)

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
chroma_client = chromadb.PersistentClient(path=str(DB_PATH))
collection = chroma_client.get_collection("ramayana_chunks")


def ask_gemini(prompt):
    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt
            )
            return response.text
        except Exception as e:
            if attempt == 2:
                raise
            wait_time = 2 ** attempt
            print(f"API error: {e}. Retrying in {wait_time}s")
            time.sleep(wait_time)


def retrieve_context(question):
    embedding = embedding_model.encode(question).tolist()
    results = collection.query(
        query_embeddings=[embedding],
        n_results=TOP_K
    )
    return "\n\n".join(results["documents"][0])


def generate_draft(question, context):
    return ask_gemini(f"""
    Answer the question using only the Ramayana context.
    Address every part of the question.
    If the context lacks information, say so.
    Do not invent facts.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """)


def critique_answer(question, context, answer):
    return ask_gemini(f"""
    Critique the draft against the question and context.
    Look for unsupported claims, contradictions, unclear
    wording, and relevant facts omitted from the draft.

    Only request a revision if the existing context
    allows you to fix an issue. Missing source information
    is not itself a reason to revise.

    Return three short sections:
    - Supported claims
    - Fixable issues (write NONE if there are none)
    - Revision instructions

    Question:
    {question}

    Context:
    {context}

    Draft:
    {answer}
    """)


def revise_answer(question, context, answer, critique):
    return ask_gemini(f"""
    Revise the draft using the critique.
    Use only the provided context.
    Preserve supported facts and remove unsupported claims.
    If information is unavailable, clearly say so.
    Return only the revised answer.

    Question:
    {question}

    Context:
    {context}

    Draft:
    {answer}

    Critique:
    {critique}
    """)


def reflection_agent(question):
    start_time = time.perf_counter()
    context = retrieve_context(question)
    answer = generate_draft(question, context)
    print("\nInitial draft:\n", answer)
    revisions = 0
    for attempt in range(1, MAX_REVISIONS + 1):
        critique = critique_answer(
            question, context, answer
        )
        print(f"\nCritique {attempt}:\n{critique}")
        # Automatic stopping condition
        if "Fixable issues\n  - NONE" in critique:
            print("\nNo fixable issues. Stopping.")
            break
        answer = revise_answer(
            question, context, answer, critique
        )
        revisions += 1
        print(f"\nRevision {revisions}:\n{answer}")

    return {
        "question": question,
        "answer": answer,
        "revisions": revisions,
        "execution_time": round(
            time.perf_counter() - start_time, 2
        )
    }


if __name__ == "__main__":
    while True:
        question = input("\nEnter your question: ").strip()
        if question.lower() == "exit":
            break
        if not question:
            continue

        result = reflection_agent(question)
        print("\nFinal Result:")
        print(json.dumps(result, indent=4, ensure_ascii=False))