"""
User Question
      ↓
Search ChromaDB
      ↓
Relevant context found?
      │
      ├── No → Gemini
      │
      └── Yes
            ↓
      Local Mini-GPT + Context
            ↓
      Quality Check
            │
            ├── Pass → Local Answer
            │
            └── Fail → Retry Local Model
                            ↓
                       Failed again?
                            ↓
                    Gemini + Context
"""

import os
import sys
import time
import importlib.util
import chromadb
from pathlib import Path
from google import genai
from google.genai import errors
from sentence_transformers import SentenceTransformer, util


# -----------------------------
# Configuration
# -----------------------------

BASE_DIR = Path(__file__).resolve().parent
WEEK5_DIR = BASE_DIR.parent / "week-5"
WEEK8_DIR = BASE_DIR.parent / "week-8"
MODEL_NAME = "gemini-3.5-flash-lite"
MAX_LOCAL_ATTEMPTS = 2
SIMILARITY_THRESHOLD = 0.35

# Starting threshold; tune using your actual retrieval results.
MAX_RETRIEVAL_DISTANCE = 0.8


# -----------------------------
# Gemini Configuration
# -----------------------------

client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"]
)
chat = client.chats.create(model=MODEL_NAME)


# -----------------------------
# Load Local Mini-GPT
# -----------------------------

LOCAL_MODEL_PATH = WEEK8_DIR / "01_local_ramayana.py"
sys.path.insert(0, str(WEEK8_DIR))
spec = importlib.util.spec_from_file_location(
    "local_ramayana",
    LOCAL_MODEL_PATH
)
local_model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(local_model)


# -----------------------------
# Load Embedding Model
# -----------------------------

print("\nLoading MiniLM...")

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

print("MiniLM loaded successfully!")


# -----------------------------
# Load ChromaDB
# -----------------------------

DB_PATH = WEEK5_DIR / "chroma_db"

db_client = chromadb.PersistentClient(
    path=str(DB_PATH)
)

collection = db_client.get_collection(
    name="ramayana_chunks"
)

print("Ramayana database loaded!")
print("Total chunks:", collection.count())


# -----------------------------
# Retrieve Relevant Context
# -----------------------------

def retrieve_context(question, top_k=3):

    print("\nSearching Ramayana database...")

    query_embedding = embedding_model.encode(
        question
    ).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )

    documents = results["documents"][0]
    distances = results["distances"][0]

    relevant_docs = []

    for document, distance in zip(documents, distances):

        print(f"Retrieval Distance: {distance:.4f}")

        if distance <= MAX_RETRIEVAL_DISTANCE:
            relevant_docs.append(document)

    if not relevant_docs:
        print("No suitable context found.")
        return ""

    print("Retrieved passages:", len(relevant_docs))

    return "\n\n".join(relevant_docs)


# -----------------------------
# Answer Quality Checker
# -----------------------------

def check_answer(question, answer):

    if not isinstance(answer, str):
        return False

    answer = answer.strip()

    if len(answer) < 3:
        return False

    invalid_answers = [
        "i don't know",
        "i do not know",
        "unknown",
        "no answer",
        "error"
    ]

    for invalid in invalid_answers:

        if invalid in answer.lower():
            return False

    embeddings = embedding_model.encode(
        [question, answer],
        convert_to_tensor=True
    )

    similarity = util.cos_sim(
        embeddings[0],
        embeddings[1]
    ).item()

    print(f"Semantic Similarity: {similarity:.4f}")

    return similarity >= SIMILARITY_THRESHOLD


# -----------------------------
# Local LLM Generation
# -----------------------------

def local_generate(question, context):

    prompt = f"""
    Answer the question using the context.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    return local_model.generate_text(prompt)


# -----------------------------
# Gemini Generation
# -----------------------------

def gemini_generate(question, context=""):

    print("\nSwitching to Gemini...")

    if context:

        prompt = f"""
        Answer the question using the provided
        context.

        If the context does not contain the answer,
        clearly say so.

        Context:
        {context}

        Question:
        {question}

        Answer:
        """

    else:

        prompt = question

    response = chat.send_message(prompt)

    return response.text


# -----------------------------
# Resilient Agent
# -----------------------------

def generate_answer(question):

    context = retrieve_context(question)

    # No relevant Ramayana context

    if not context:

        print("\nRouting directly to Gemini.")

        answer = gemini_generate(question)

        return answer, "Gemini"


    # Try Local LLM twice

    for attempt in range(1, MAX_LOCAL_ATTEMPTS + 1):

        try:

            print(
                f"\nLocal LLM: Attempt "
                f"{attempt}/{MAX_LOCAL_ATTEMPTS}"
            )

            answer = local_generate(question, context)

            print("\nLocal Generated Answer:", answer)

            print("\nChecking answer quality...")

            if check_answer(question, answer):

                print("Quality Check: Passed")

                return answer, "Local LLM"

            print("Quality Check: Failed")

        except Exception as e:

            print("Local Model Error:", e)

        if attempt < MAX_LOCAL_ATTEMPTS:

            print("\nRetrying Local LLM...")


    # Gemini fallback

    print("\nLocal model failed twice.")

    answer = gemini_generate(question, context)

    return answer, "Gemini"


# -----------------------------
# Main Chat Loop
# -----------------------------

while True:

    question = input("\nYou: ")

    if question.lower() == "exit":
        break

    start_time = time.perf_counter()

    try:

        answer, model_used = generate_answer(question)

        print(f"\nModel Used: {model_used}")

        print("\nAgent:", answer)

    except errors.APIError as e:

        print("Gemini API Error:", e)

    except Exception as e:

        print("Agent Error:", e)

    finally:

        elapsed = time.perf_counter() - start_time

        print(f"\nExecution Time: {elapsed:.2f}s")