import os
import json
import sys
import importlib.util
from pathlib import Path

import chromadb

from google import genai
from sentence_transformers import SentenceTransformer

# -----------------------------------
# 1. Configuration
# -----------------------------------

BASE_DIR = Path(__file__).resolve().parent

CHROMA_PATH = BASE_DIR.parent / "week-5" / "chroma_db"

MAX_ATTEMPTS = 3

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

GEMINI_MODEL = "gemini-3.5-flash-lite"

# -----------------------------------
# 2. Load ChromaDB
# -----------------------------------

print("Loading ChromaDB...")

chroma_client = chromadb.PersistentClient(
    path=str(CHROMA_PATH)
)

collection = chroma_client.get_collection(
    name="ramayana_chunks"
)

# -----------------------------------
# 3. Load embedding model
# -----------------------------------

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

# -----------------------------------
# 4. Load local LLM
# -----------------------------------

print("Loading local LLM...")

week8_path = BASE_DIR.parent / "week-8"

# Allow Python to import model.py from Week 8
sys.path.insert(0, str(week8_path))

local_model_path = week8_path / "01_local_ramayana.py"

spec = importlib.util.spec_from_file_location(
    "local_ramayana",
    local_model_path
)

local_model = importlib.util.module_from_spec(spec)

spec.loader.exec_module(local_model)

# -----------------------------------
# 5. Retrieve context
# -----------------------------------

def retrieve_context(question):

    query_embedding = embedding_model.encode(
        question
    ).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3
    )

    documents = results["documents"][0]

    return "\n\n".join(documents)


# -----------------------------------
# 6. Local LLM answer
# -----------------------------------

def local_answer(question, context):

    prompt = f"""
    Answer the question using the provided context.

    If the context does not contain the answer,
    clearly say so.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    return local_model.generate_text(prompt)


# -----------------------------------
# 7. Gemini decision maker
# -----------------------------------

def make_decision(question, context, answer):

    prompt = f"""
    You are a decision-making component
    of a RAG agent.

    Evaluate the local answer using the context.

    Question:
    {question}

    Retrieved context:
    {context}

    Local answer:
    {answer}

    Choose exactly one action:

    ANSWER:
    The local answer is supported by the context
    and answers the question.

    RETRY:
    The context is insufficient, but another
    search may help.

    FALLBACK:
    The context contains the answer, but the
    local model failed to generate it correctly.

    STOP:
    The available information is insufficient
    and further attempts are unlikely to help.

    Return only a JSON object:

    {{
        "action": "ANSWER",
        "reason": "Explanation of the decision"
    }}
    """

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config={
            "response_mime_type": "application/json"
        }
    )

    return json.loads(response.text)


# -----------------------------------
# 8. Gemini fallback
# -----------------------------------

def gemini_answer(question, context):

    prompt = f"""
    Answer the question using only the
    provided context.

    If the answer is not available,
    clearly say so.

    Context:
    {context}

    Question:
    {question}
    """

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt
    )

    return response.text


# -----------------------------------
# 9. Main agent
# -----------------------------------

def run_agent(question):

    for attempt in range(1, MAX_ATTEMPTS + 1):

        print(f"\nAttempt: {attempt}")

        # Retrieve context

        context = retrieve_context(question)

        # Generate local answer

        answer = local_answer(question, context)

        print("\nLocal Answer:")
        print(answer)

        # Ask Gemini to make a decision

        decision = make_decision(
            question,
            context,
            answer
        )

        action = decision.get("action", "STOP")

        print("\nDecision:", action)
        print("Reason:", decision.get("reason"))

        # Execute the selected action

        if action == "ANSWER":

            return answer

        elif action == "RETRY":

            continue

        elif action == "FALLBACK":

            print("Switching to Gemini...")

            return gemini_answer(question, context)

        elif action == "STOP":

            return "Insufficient information."

        else:

            return "Invalid decision."

    return "Maximum attempts reached."


# -----------------------------------
# 10. User interaction
# -----------------------------------

if __name__ == "__main__":

    while True:

        question = input("\nAsk a question: ")

        if question.lower() == "exit":
            break

        answer = run_agent(question)

        print("\nFinal Answer:")
        print(answer)