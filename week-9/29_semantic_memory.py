"""
User Question + Agent Answer
            ↓
      Save to SQLite
            ↓
       Generate ID
            ↓
     MiniLM Embedding
            ↓
   Save ID + Vector to ChromaDB

   When the user asks another question 
New Question
     ↓
MiniLM Embedding
     ↓
ChromaDB Similarity Search
     ↓
Retrieve Matching Memory IDs
     ↓
Fetch Actual Answers from SQLite
     ↓
Pass Relevant Memory to Agent


New Architecture 
User Question
      ↓
Search Memory ChromaDB
      ↓
Fetch matching conversations from SQLite
      ↓
Use history to understand the question
      ↓
Router Agent
      ├── Retrieval → Ramayana ChromaDB
      │                    ↓
      │               Local Mini-GPT
      │                    ↓
      │               Verification
      │                    ↓
      │          Gemini fallback if rejected
      ├── Calculator
      └── General → Gemini
      ↓
Save conversation to SQLite + Memory ChromaDB
"""

import sqlite3
import chromadb
import importlib.util
from pathlib import Path
from sentence_transformers import SentenceTransformer

BASE_PATH = Path(__file__).resolve().parent
CHROMA_PATH = BASE_PATH / "memory_chroma_db"

spec = importlib.util.spec_from_file_location(
    "memory_db",
    BASE_PATH / "27_long_term_memory.py"
)
memory_db = importlib.util.module_from_spec(spec)
spec.loader.exec_module(memory_db)

memory_db.initialize_memory()

print("Loading model....")
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

client_db = chromadb.PersistentClient(path=str(CHROMA_PATH))
collection = client_db.get_or_create_collection(
    name="conversation_memory",
    metadata={"hnsw:space": "cosine"}
)
print("Memory ChromaDB connected.")


def generate_embedding(text):
    embedding = embedding_model.encode(text)
    return embedding.tolist()


def sync_memories():
    with sqlite3.connect(memory_db.DB_PATH) as conn:
        cursor = conn.execute(
            """
            SELECT id, question
            FROM memories
            """
        )
        memories = cursor.fetchall()

    for memory_id, question in memories:
        chroma_id = str(memory_id)
        existing = collection.get(ids=[chroma_id])
        if existing["ids"]:
            continue

        embedding = generate_embedding(question)
        collection.upsert(
            ids=[chroma_id],
            embeddings=[embedding],
            documents=[question],
            metadatas=[{"sqlite_id": memory_id}]
        )

    print("Memory synchronization completed.")


def search_memory(question, threshold=0.85):
    if collection.count() == 0:
        return None

    embedding = generate_embedding(question)
    results = collection.query(
        query_embeddings=[embedding],
        n_results=1,
        include=["distances", "documents"]
    )

    if not results["ids"][0]:
        return None

    memory_id = int(results["ids"][0][0])
    distance = results["distances"][0][0]
    similarity = 1 - distance
    print(f"Similarity: {similarity:.4f}")

    if similarity < threshold:
        return None

    with sqlite3.connect(memory_db.DB_PATH) as conn:
        cursor = conn.execute(
            """
            SELECT question, answer, route
            FROM memories
            WHERE id = ?
            """,
            (memory_id,)
        )
        row = cursor.fetchone()

    if row is None:
        return None

    return {
        "id": memory_id,
        "question": row[0],
        "answer": row[1],
        "route": row[2],
        "similarity": similarity
    }


def save_semantic_memory(question, answer, route):
    memory_db.save_memory(
        question,
        answer,
        route
    )
    sync_memories()
    print("Memory saved to SQLite and ChromaDB.")


if __name__ == "__main__":
    sync_memories()

    while True:
        question = input("\nEnter question: ").strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        result = search_memory(question)

        if result:
            print("\n[Cache Hit]")
            print("Previous Question:", result["question"])
            print("Answer:", result["answer"])
        else:
            print("\n[Cache Miss]")
            answer = input("Enter answer: ")
            route = input("Enter route: ")
            save_semantic_memory(
                question,
                answer,
                route
            )
