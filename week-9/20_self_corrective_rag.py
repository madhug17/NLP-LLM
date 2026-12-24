import os
import json
import chromadb
import time
from sentence_transformers import SentenceTransformer
from google import genai
from google.genai import types,errors
from pathlib import Path
MODEL_NAME = "gemini-3.5-flash-lite"
MAX_ATTEMPTS = 3
TOP_K = 5
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR.parent/"week-5" / "chroma_db"
API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("GEMINI_API_KEY is missing")
client = genai.Client(api_key=API_KEY)
embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)
client_db = chromadb.PersistentClient(
    path=str(DB_PATH)
)
collection = client_db.get_collection(
    name="ramayana_chunks"
)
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
            wait_time = 2**attempt
            print(f"API error: {e}")
            print(f"Retrying in {wait_time}s")
            time.sleep(wait_time)
def retrieve_documents(query,top_k):
    embedding = embedding_model.encode(
        query
    ).tolist()
    results = collection.query(
        query_embeddings=[embedding],
        n_results=top_k
    )
    return results["documents"][0]
def generate_answer(question, documents):
    context = "\n\n".join(documents)
    prompt = f"""
    Answer the question using only the
    provided Ramayana context.

    Answer every part of the question.

    If information is missing, clearly
    state which part cannot be answered.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """
    return ask_gemini(prompt)
def verify_answer(question, answer, documents):
    context = "\n\n".join(documents)
    prompt = f"""
    Evaluate the following answer.

    Check whether:
    1. Every part of the question is answered.
    2. The answer is supported by the context.
    3. Any information is missing.

    Return ONLY valid JSON:

    {{
        "complete": true,
        "missing_information": []
    }}

    If incomplete, set complete to false
    and list the missing information.

    Question:
    {question}

    Answer:
    {answer}

    Context:
    {context}
    """

    response = ask_gemini(prompt)

    response = response.strip()

    if response.startswith("```"):
        response = response.split("\n", 1)[1]
        response = response.rsplit("```", 1)[0]

    return json.loads(response)
def rewrite_query(question, missing_information):
    prompt = f"""
    Rewrite the search query to find the
    missing information in the Ramayana.

    Focus only on the missing information.

    Original question:
    {question}

    Missing information:
    {missing_information}

    Return only the new search query.
    """

    return ask_gemini(prompt).strip()
def self_corrective_agent(question):
    start_time = time.perf_counter()
    search_query = question
    all_documents = []
    for attempt in range(1,MAX_ATTEMPTS+1):
        print(f"\n{'=' * 50}")
        print(f"Attempt: {attempt}")
        print(f"{'=' * 50}")
        print("Search Query:", search_query)
        top_k = TOP_K * attempt
        print("Top K:", top_k)
        documents = retrieve_documents(
            search_query,
            top_k
        )
        # Remove duplicate documents
        for doc in documents:
            if doc not in all_documents:
                all_documents.append(doc)
        print("Total unique documents:",
              len(all_documents))
        answer = generate_answer(
            question,
            all_documents
        )
        print("\nGenerated Answer:")
        print(answer)
        verification = verify_answer(
            question,
            answer,
            all_documents
        )
        print("\nVerification:")
        print(verification)
        if verification["complete"]:
            print("\nAnswer is complete.")
            break
        if attempt < MAX_ATTEMPTS:
            missing = verification[
                "missing_information"
            ]
            print("\nMissing Information:")
            print(missing)
            search_query = rewrite_query(
                question,
                missing
            )
            print("\nRewritten Query:")
            print(search_query)
    end_time = time.perf_counter()

    return {
        "question": question,
        "answer": answer,
        "attempts": attempt,
        "execution_time": round(
            end_time - start_time, 2
        )
    }


# ==========================================
# 10. Main
# ==========================================

if __name__ == "__main__":

    while True:

        question = input(
            "\nEnter your question: "
        )

        if question.lower() in ("exit", "stop"):
            break

        result = self_corrective_agent(
            question
        )

        print("\nFinal Result:")

        print(
            json.dumps(
                result,
                indent=4,
                ensure_ascii=False
            )
        )