import os
from pathlib import Path
import chromadb
import importlib
import sys
from google import genai
from google.genai import types
from sentence_transformers import SentenceTransformer
import time

client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"]
)
week8_path = (
    Path(__file__).resolve().parent.parent
    / "week-8"
)
sys.path.insert(0, str(week8_path))
local_model = importlib.import_module(
    "01_local_ramayana"
)
generate_text = local_model.generate_text
MODEL_NAME = "gemini-3.5-flash-lite"

print("Loading embedding model...")

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

db_path = (
    Path(__file__).resolve().parent.parent
    / "week-5"
    / "chroma_db"
)

if not db_path.exists():
    raise FileNotFoundError(f"Database not found: {db_path}")

chroma_client = chromadb.PersistentClient(
    path=str(db_path)
)

collection = chroma_client.get_collection(
    name="ramayana_chunks"
)

print("Total chunks:", collection.count())


def search_ramayana(question: str) -> str:
    """Search the Ramayana knowledge base."""

    start_time = time.perf_counter()

    try:
        print("\nTool called: search_ramayana")
        print("Search query:", question)

        query_embedding = embedding_model.encode(
            question
        ).tolist()
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=3
        )

        documents = results["documents"][0]

        print("Documents retrieved:", len(documents))

        return "\n\n".join(documents)

    except Exception as e:
        print("Search failed:", e)

        return (
            "ERROR: Ramayana database search failed. "
            "Do not answer from memory."
        )

    finally:
        end  = time.perf_counter() - start_time
        print(f"Search tool time: {end:.2f}s")


def get_database_info() -> str:
    """Return the Ramayana database collection name
    and the total number of stored chunks.
    """
    print("\nTool called: get_database_info")

    return (
        f"Collection name: {collection.name}\n"
        f"Total chunks: {collection.count()}"
    )


def generate_local_text(prompt: str) -> str:
    """Generate text using the locally trained Mini-GPT model."""
    start = time.perf_counter()
    print("\nText generator: Local Mini-GPT")
    output = generate_text(prompt)
    end_time = time.perf_counter()
    print(f"Tool time: {end_time - start:.2f}s")
    return output


tools = [
    search_ramayana,
    get_database_info,
    generate_local_text
]
print(f"\nAgent Model: {MODEL_NAME}")

chat = client.chats.create(
    model=MODEL_NAME,
    config=types.GenerateContentConfig( # GenerateContentConfig is for behavior 
        tools=tools,
        system_instruction="""
        You are a Ramayana AI assistant.
        Available tools:
        1. search_ramayana
           Use for Ramayana questions.
        2. get_database_info
           Use for database information.
        3. generate_local_text
           Use when the user explicitly requests
           text generation using the local Mini-GPT model.
        For general questions, answer directly.
        """
    )
)

print("\nMulti-Tool AI Agent Started!")
print("Type 'exit' to stop.")

while True:

    question = input("\nYou: ")

    if question.lower() == "exit":
        break

    try:
        start_time = time.perf_counter() # perf means performance 
        print(f"\nAgent Model: {MODEL_NAME}")
        response = chat.send_message(question)
        end_time = time.perf_counter()
        execution_timing = end_time - start_time
        #print(f"\nAgent model: {MODEL_NAME}")
        print("\nAgent:", response.text)
        print(f"\nExecution Time: {execution_timing:.2f} seconds")

    except Exception as e:
        print("Error:", e)
    