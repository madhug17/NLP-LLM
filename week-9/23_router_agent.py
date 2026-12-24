import os
import json
import time
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer
from google import genai


# ==========================================
# 1. Configuration
# ==========================================

MODEL_NAME = "gemini-3.5-flash-lite"
TOP_K = 5

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR.parent / "week-5" / "chroma_db"

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY is missing")

client = genai.Client(api_key=API_KEY)


# ==========================================
# 2. Load Embedding Model and Database
# ==========================================

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

chroma_client = chromadb.PersistentClient(
    path=str(DB_PATH)
)

collection = chroma_client.get_collection(
    name="ramayana_chunks"
)


# ==========================================
# 3. Gemini Function
# ==========================================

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

            print(f"API error: {e}")
            print(f"Retrying in {wait_time}s")

            time.sleep(wait_time)


# ==========================================
# 4. Router Agent
# ==========================================

def router_agent(question):

    print("\n[Router Agent]")

    prompt = f"""
    You are an intelligent routing agent.

    Select exactly one route for the user's question.

    Available routes:

    1. retrieval
       Use when the question is about Ramayana,
       its characters, events, relationships,
       or information in the Ramayana documents.

    2. calculator
       Use when the question requires basic
       arithmetic calculations.

    3. general
       Use when the question is a general knowledge
       question unrelated to Ramayana.

    Return ONLY valid JSON.

    Format:
    {{
        "route": "retrieval",
        "reason": "Question is about Ramayana"
    }}

    Question:
    {question}
    """

    response = ask_gemini(prompt).strip()

    if response.startswith("```"):
        response = response.split("\n", 1)[1]
        response = response.rsplit("```", 1)[0]

    decision = json.loads(response)

    print("Selected Route:", decision["route"])
    print("Reason:", decision["reason"])

    return decision


# ==========================================
# 5. Research Agent
# ==========================================

def research_agent(question):

    print("\n[Research Agent]")

    embedding = embedding_model.encode(
        question
    ).tolist()

    results = collection.query(
        query_embeddings=[embedding],
        n_results=TOP_K
    )

    documents = results["documents"][0]

    print("Documents retrieved:", len(documents))

    return "\n\n".join(documents)


# ==========================================
# 6. Answer Agent
# ==========================================

def answer_agent(question, context):

    print("\n[Answer Agent]")

    prompt = f"""
    Answer the question using only
    the provided Ramayana context.

    Do not invent facts.

    If information is missing, clearly say so.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    return ask_gemini(prompt)


# ==========================================
# 7. Calculator Agent
# ==========================================

def calculator_agent(question):

    print("\n[Calculator Agent]")

    prompt = f"""
    Extract the arithmetic operation from the question.

    Supported operations:
    add, subtract, multiply, divide.

    Return ONLY valid JSON:

    {{
        "operation": "add",
        "a": 10,
        "b": 5
    }}

    Question:
    {question}
    """

    response = ask_gemini(prompt).strip()

    if response.startswith("```"):
        response = response.split("\n", 1)[1]
        response = response.rsplit("```", 1)[0]

    data = json.loads(response)

    a = float(data["a"])
    b = float(data["b"])
    operation = data["operation"]

    if operation == "add":
        return a + b

    elif operation == "subtract":
        return a - b

    elif operation == "multiply":
        return a * b

    elif operation == "divide":

        if b == 0:
            return "Cannot divide by zero."

        return a / b

    return "Unsupported operation."


# ==========================================
# 8. General Agent
# ==========================================

def general_agent(question):

    print("\n[General Agent]")

    return ask_gemini(question)


# ==========================================
# 9. Coordinator Agent
# ==========================================

def coordinator_agent(question):

    start_time = time.perf_counter()

    decision = router_agent(question)

    route = decision["route"]

    # Document retrieval

    if route == "retrieval":

        context = research_agent(question)

        answer = answer_agent(
            question,
            context
        )

    # Calculator

    elif route == "calculator":

        answer = calculator_agent(question)

    # General knowledge

    elif route == "general":

        answer = general_agent(question)

    else:

        answer = "Invalid route selected."

    return {
        "question": question,
        "selected_route": route,
        "reason": decision["reason"],
        "answer": answer,
        "execution_time": round(
            time.perf_counter() - start_time, 2
        )
    }


# ==========================================
# 10. Main
# ==========================================

if __name__ == "__main__":

    while True:

        question = input(
            "\nEnter your question: "
        ).strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        result = coordinator_agent(question)

        print("\nFinal Result:")

        print(
            json.dumps(
                result,
                indent=4,
                ensure_ascii=False
            )
        )