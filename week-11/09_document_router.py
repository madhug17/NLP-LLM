"""
The router will automatically decide which documents to search, and ChromaDB will apply the metadata filter.

[ ChromaDB Folder ] ──(connects)──► [ collection ] (Contains all your PDF chunks)
                                         │
                               (scans metadata tags)
                                         ▼
                              [ AVAILABLE_DOCUMENTS ]
                         e.g., ["hr.pdf", "tax.pdf", "it.pdf"]

"""
from pathlib import Path
import os
import json
import chromadb
from sentence_transformers import SentenceTransformer
from google import genai
from google.genai import types

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "chroma_db"
COLLECTION_NAME = "multi_document_chunks"
TOP_K = 20
MODEL_NAME = "gemini-3.5-flash-lite"

client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"]
)
db_client = chromadb.PersistentClient(
    path=str(DB_PATH)
)
collection = db_client.get_collection(
    name=COLLECTION_NAME
)

print("Total chunks:", collection.count())
print("Loading embedding model...")
embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2",
    device="cpu"
)
print("Embedding model loaded")


def get_available_documents():
    data = collection.get(
        include=["metadatas"]
    )
    filenames = set()
    # FIX 1: Iterate over data["metadatas"], not data["embeddings"]
    for metadata in data["metadatas"]:
        if metadata and "filename" in metadata:
            filenames.add(metadata["filename"])
    return sorted(filenames)


AVAILABLE_DOCUMENTS = get_available_documents()
print("\nAvailable documents:")
for filename in AVAILABLE_DOCUMENTS:
    print("-", filename)


# FIX 2: Renamed from router_question to route_question
def route_question(question):
    prompt = f"""
You are a document routing system.

Select the relevant documents required to answer
the user's question.

Available documents:
{json.dumps(AVAILABLE_DOCUMENTS)}

Rules:
1. Use only filenames from the available documents.
2. Select one document for a single-document question.
3. Select multiple documents for comparison questions
   when evidence from multiple documents is needed.
4. Select all documents for general questions
   that require searching the entire collection.
5. If uncertain, select all documents.

Return JSON in this format:

{{
    "route": "single",
    "documents": ["filename.pdf"],
    "reason": "Reason for selecting the document"
}}

Allowed route values:
- single
- multiple
- all

Question:
{question}
"""
    # FIX 3 & 4: Use client.models and types.GenerateContentConfig
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json"
        )
    )

    # FIX 5: Fixed indentation inside the try/except block
    try:
        result = json.loads(response.text)
        selected_documents = [
            filename
            for filename in result.get("documents", [])
            if filename in AVAILABLE_DOCUMENTS
        ]
        if not selected_documents:
            selected_documents = AVAILABLE_DOCUMENTS

        selected_documents = list(
            dict.fromkeys(selected_documents)
        )

        if set(selected_documents) == set(AVAILABLE_DOCUMENTS):
            route = "all"
        elif len(selected_documents) == 1:
            route = "single"
        else:
            route = "multiple"

        return {
            "route": route,
            "documents": selected_documents,
            "reason": result.get("reason", "")
        }

    except (json.JSONDecodeError, TypeError):
        return {
            "route": "all",
            "documents": AVAILABLE_DOCUMENTS,
            "reason": "Fallback to all documents"
        }


def generate_embedding(question):
    embedding = embedding_model.encode(
        question,
        normalize_embeddings=True
    )
    return embedding.tolist()


def retrieve_documents(question, selected_documents):
    query_embedding = generate_embedding(question)

    # FIX 6: Skip metadata filter if searching all documents or if list is empty
    if not selected_documents or set(selected_documents) == set(AVAILABLE_DOCUMENTS):
        metadata_filter = None
    elif len(selected_documents) == 1:
        metadata_filter = {
            "filename": selected_documents[0]
        }
    else:
        metadata_filter = {
            "filename": {
                "$in": selected_documents
            }
        }

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=TOP_K,
        where=metadata_filter,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )
    return results


def display_results(results):
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    print("\n--- Retrieved Chunks ---")

    for rank, (document, metadata, distance) in enumerate(
        zip(documents, metadatas, distances),
        start=1
    ):
        similarity = 1 - distance

        print(f"\nRank: {rank}")
        print(f"Similarity: {similarity:.4f}")
        print("Filename:", metadata.get("filename"))
        print("Page:", metadata.get("page_number"))
        print("Chunk:", metadata.get("chunk_index"))
        print("Text:", document[:300])


if __name__ == "__main__":
    while True:
        question = input("\nEnter question: ")

        if question.lower() == "exit":
            break

        routing_result = route_question(question)

        print("\n--- Routing Decision ---")
        print("Route:", routing_result["route"])
        print("Selected documents:")
        for filename in routing_result["documents"]:
            print("-", filename)
        print("Reason:", routing_result["reason"])

        results = retrieve_documents(
            question,
            routing_result["documents"]
        )

        display_results(results)
