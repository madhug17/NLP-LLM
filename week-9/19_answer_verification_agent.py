import os
import time
import json
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer
from google import genai
from google.genai import types, errors

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR.parent / "week-5" / "chroma_db"
COLLECTION_NAME = "ramayana_chunks"
MODEL_NAME = "gemini-3.5-flash-lite"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
MAX_ATTEMPTS = 3
MAX_API_RETRIES = 3
TOP_K = 5

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

print("Connecting to ChromaDB...")
client_db = chromadb.PersistentClient(path=str(DB_PATH))
collection = client_db.get_collection(COLLECTION_NAME)
print("Total chunks:", collection.count())

print("Loading embedding model...")
embedding_model = SentenceTransformer(EMBEDDING_MODEL)


def call_gemini(prompt, json_mode=False):
    for attempt in range(1, MAX_API_RETRIES + 1):
        try:
            config = types.GenerateContentConfig(temperature=0)
            if json_mode:
                config.response_mime_type = "application/json"
            response = client.models.generate_content(
                contents=prompt,
                model=MODEL_NAME,
                config=config
            )
            if not response.text:
                raise ValueError("Gemini returned an empty response.")
            return response.text
        except (errors.ServerError, errors.ClientError) as e:
            if e.code not in (429, 500, 502, 503, 504):
                raise
            if attempt == MAX_API_RETRIES:
                raise
            wait_time = 2 ** attempt
            print(f"\nGemini API error: {e.code}")
            print(f"Retry {attempt}/{MAX_API_RETRIES} in {wait_time} seconds...")
            time.sleep(wait_time)


def gemini_json(prompt):
    response = call_gemini(prompt, json_mode=True)
    return json.loads(response)


def decompose_question(question):
    prompt = f"""
    Break the user's question into independent
    sub-questions.

    Preserve the original meaning.

    Make every sub-question standalone.
    Replace pronouns with the actual names
    when the original question makes them clear.

    Return JSON:

    {{
        "questions": [
            "Sub-question 1",
            "Sub-question 2"
        ]
    }}

    User question:
    {question}
    """
    result = gemini_json(prompt)
    return result["questions"] or [question]


def search_ramayana(question, top_k=TOP_K):
    query_embedding = embedding_model.encode(question).tolist()
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count()),
        include=["documents"]
    )
    return results["documents"][0]


def rewrite_query(question, previous_queries):
    prompt = f"""
    You are a retrieval query rewriting agent.

    The previous searches did not retrieve
    sufficient evidence from the Ramayana.

    Rewrite the question as a different
    search query.

    Use explicit character names and relevant
    relationships.

    Avoid repeating previous queries.

    Do not invent answers.

    Missing question:
    {question}

    Previous search queries:
    {json.dumps(previous_queries)}

    Return JSON:

    {{
        "query": "New search query"
    }}
    """
    result = gemini_json(prompt)
    return result["query"]


def generate_answer(question, documents):
    context = "\n\n".join(documents)
    prompt = f"""
    Answer the user's question using ONLY
    the provided Ramayana context.

    Answer every part of the question.

    If information is missing, clearly state
    which part cannot be answered.

    Do not invent information.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """
    return call_gemini(prompt)


def verify_answer(question, sub_questions, answer, documents):
    context = "\n\n".join(documents)
    prompt = f"""
    You are an answer verification agent.

    Check whether the answer addresses every
    sub-question using the provided context.

    A statement saying information is missing
    does NOT count as an answered sub-question.

    Check that the answers are supported
    by the context.

    Original question:
    {question}

    Sub-questions:
    {json.dumps(sub_questions)}

    Generated answer:
    {answer}

    Retrieved context:
    {context}

    Return JSON:

    {{
        "complete": false,
        "missing_questions": [],
        "reason": ""
    }}

    Put unanswered or unsupported sub-questions
    into missing_questions.

    Only set complete to true when all
    sub-questions are supported.
    """
    return gemini_json(prompt)


def verification_agent(question):
    print("\n" + "=" * 50)
    print("QUESTION:", question)
    print("=" * 50)
    sub_questions = decompose_question(question)
    print("\nSub-questions:")
    for q in sub_questions:
        print("-", q)
    pending_questions = sub_questions.copy()
    all_documents = []
    search_history = {}
    answer = ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        print("\n" + "-" * 50)
        print("Attempt:", attempt)
        print("-" * 50)
        current_k = TOP_K * attempt
        print("Retrieval TOP_K:", current_k)
        for q in pending_questions:
            if q not in search_history:
                search_history[q] = []
            if attempt == 1:
                search_query = q
            else:
                search_query = rewrite_query(q, search_history[q])
            search_history[q].append(search_query)
            print("\nSearching:", search_query)
            documents = search_ramayana(search_query, top_k=current_k)
            new_chunks = 0
            for doc in documents:
                if doc not in all_documents:
                    all_documents.append(doc)
                    new_chunks += 1
            print("New chunks:", new_chunks)
        print("\nTotal unique chunks:", len(all_documents))
        answer = generate_answer(question, all_documents)
        print("\nGenerated Answer:")
        print(answer)
        verification = verify_answer(
            question,
            sub_questions,
            answer,
            all_documents
        )
        print("\nVerification:")
        print(json.dumps(verification, indent=4, ensure_ascii=False))
        if verification["complete"] is True:
            print("\nAnswer verified successfully.")
            return answer
        pending_questions = verification.get("missing_questions", [])
        if not pending_questions:
            pending_questions = sub_questions.copy()
        print("\nMissing Questions:")
        for q in pending_questions:
            print("-", q)
    print("\nMaximum attempts reached.")
    return answer


if __name__ == "__main__":
    while True:
        question = input("\nAsk a question (exit to stop): ").strip()
        if question.lower() == "exit":
            break
        if not question:
            continue
        try:
            answer = verification_agent(question)
            print("\n" + "=" * 50)
            print("FINAL ANSWER")
            print("=" * 50)
            print(answer)
        except Exception as e:
            print("\nAgent error:", e)
