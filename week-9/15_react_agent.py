import os
import json
import sys
import importlib.util
import operator
from pathlib import Path
import chromadb
from google import genai
from sentence_transformers import SentenceTransformer

# -----------------------------------
# 1. Configuration
# -----------------------------------

BASE_DIR = Path(__file__).resolve().parent
CHROMA_PATH = BASE_DIR.parent / "week-5" / "chroma_db"
MAX_STEPS = 6
GEMINI_MODEL = "gemini-3.5-flash-lite"
client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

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
sys.path.insert(0, str(week8_path))
local_model_path = week8_path / "01_local_ramayana.py"
spec = importlib.util.spec_from_file_location(
    "local_ramayana",
    local_model_path
)
local_model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(local_model)

# -----------------------------------
# 5. Ramayana search tool
# -----------------------------------

def search_ramayana(query):

    query_embedding = embedding_model.encode(
        query
    ).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3
    )

    documents = results["documents"][0]

    return "\n\n".join(documents)


# -----------------------------------
# 6. Local LLM tool
# -----------------------------------

def local_llm(question, context):

    prompt = f"""
    Answer the question using the context.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    return local_model.generate_text(prompt)


# -----------------------------------
# 7. Calculator tool
# -----------------------------------

def calculator(a, b, operation):

    operations = {
        "add": operator.add,
        "subtract": operator.sub,
        "multiply": operator.mul,
        "divide": operator.truediv
    }

    if operation not in operations:
        return "Invalid operation."

    try:

        result = operations[operation](
            float(a),
            float(b)
        )

        return str(result)

    except (ValueError, TypeError, ZeroDivisionError) as e:

        return f"Calculation error: {e}"


# -----------------------------------
# 8. Gemini decision maker
# -----------------------------------

def choose_action(question, history):

    prompt = f"""
    You are a ReAct agent.

    Your job is to select the next action
    based on the user question and previous
    tool observations.

    Available tools:

    1. search_ramayana
       Search the Ramayana knowledge base.
       Arguments:
       {{"query": "search query"}}

    2. local_llm
       Generate an answer using retrieved context.
       Arguments:
       {{"question": "question", "context": "context"}}

    3. calculator
       Perform arithmetic.
       Arguments:
       {{"a": 10, "b": 5, "operation": "multiply"}}

       Supported operations:
       add, subtract, multiply, divide

    4. finish
       Return the final answer when enough
       information has been collected.
       Arguments:
       {{"answer": "final answer"}}

    Rules:
    - Use search_ramayana for Ramayana facts.
    - Use local_llm after retrieving context.
    - Use calculator for arithmetic.
    - Use previous observations to select
      the next action.
    - Do not invent tool results.
    - Do not repeat identical searches
      without a good reason.
    - If information is insufficient,
      acknowledge it in the final answer.

    User question:
    {question}

    Previous observations:
    {json.dumps(history, indent=2)}

    Return only JSON:

    {{
        "action": "search_ramayana",
        "arguments": {{
            "query": "your search query"
        }},
        "reason": "Why this action is needed"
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
# 9. Execute selected tool
# -----------------------------------

def execute_tool(action, arguments):

    if action == "search_ramayana":

        return search_ramayana(
            arguments["query"]
        )

    elif action == "local_llm":

        return local_llm(
            arguments["question"],
            arguments["context"]
        )

    elif action == "calculator":

        return calculator(
            arguments["a"],
            arguments["b"],
            arguments["operation"]
        )

    else:

        return "Unknown tool."


# -----------------------------------
# 10. ReAct agent loop
# -----------------------------------

def run_agent(question):

    history = []

    for step in range(1, MAX_STEPS + 1):

        print(f"\n========== STEP {step} ==========")

        # Gemini selects the next action

        decision = choose_action(
            question,
            history
        )

        action = decision.get("action")

        arguments = decision.get("arguments", {})

        reason = decision.get("reason", "")

        print("\nReason:", reason)

        print("Action:", action)

        print("Arguments:", arguments)

        # Finish when enough information exists

        if action == "finish":

            return arguments.get(
                "answer",
                "Insufficient information."
            )

        # Execute the selected tool

        try:

            observation = execute_tool(
                action,
                arguments
            )

        except (KeyError, TypeError, ValueError) as e:

            observation = f"Tool error: {e}"

        print("\nObservation:")

        print(str(observation)[:500])

        # Store the result for the next step

        history.append({
            "action": action,
            "arguments": arguments,
            "observation": str(observation)[:4000]
        })

    return "Maximum steps reached."
while True:
    question = "exit"
    break

# -----------------------------------
# 11. User interaction
# -----------------------------------

if __name__ == "__main__":

    while True:

        question = input("\nAsk a question: ")

        if question.lower() == "exit":
            break

        answer = run_agent(question)

        print("\nFinal Answer:")

        print(answer)