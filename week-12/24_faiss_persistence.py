import faiss
import chromadb
import numpy as np
import json
from pathlib import Path
from sentence_transformers import SentenceTransformer
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR.parent / "week-11" / "chroma_db"
INDEX_PATH = BASE_DIR / "faiss_index.bin" # stores the Faiss vector 
IDS_PATH = BASE_DIR / "faiss_ids.json" # it will maps FAISS positions to ChromaDB chunk IDs.
COLLECTION_NAME = "multi_document_chunks"
TOP_K = 5
print("Loading embedding model...")
model = SentenceTransformer(
    "all-MiniLM-L6-v2",
    device="cpu"
)
client = chromadb.PersistentClient(path=str(DB_PATH))
collection = client.get_collection(
    name=COLLECTION_NAME
)
if INDEX_PATH.exists() and IDS_PATH.exists():
    print("Loading saved FAISS index...")
    index = faiss.read_index(str(INDEX_PATH))
    with open(IDS_PATH, "r", encoding="utf-8") as f:
        ids = json.load(f)
else:
    print("Creating FAISS index...")
    data = collection.get(include=["embeddings"])
    ids = data["ids"]
    embeddings = np.asarray(
        data["embeddings"],
        dtype="float32"
    )
    faiss.normalize_L2(embeddings)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)
    faiss.write_index(index, str(INDEX_PATH))

    with open(IDS_PATH, "w", encoding="utf-8") as f:
        json.dump(ids, f)

    print("FAISS index and IDs saved successfully!")

print("Total FAISS vectors:", index.ntotal)
def search(question):

    query_embedding = model.encode(
        [question],
        convert_to_numpy=True
    ).astype("float32")

    faiss.normalize_L2(query_embedding)

    scores, indices = index.search(query_embedding, TOP_K)

    print("\n--- FAISS SEARCH RESULTS ---")

    for i, idx in enumerate(indices[0]):

        if idx == -1:
            continue

        chunk_id = ids[idx]

        result = collection.get(
            ids=[chunk_id],
            include=["documents", "metadatas"]
        )

        metadata = result["metadatas"][0] or {}

        print(f"\nRank: {i + 1}")
        print(f"Similarity: {scores[0][i]:.4f}")
        print("Chunk ID:", chunk_id)
        print("Filename:", metadata.get("filename"))
        print("Page:", metadata.get("page_number"))
        print("Content:", result["documents"][0])

# ==========================================
# 6. CHAT INTERFACE
# ==========================================

if __name__ == "__main__":

    print("\nFAISS Retrieval Started")
    print("Type 'exit' to stop.")

    while True:

        question = input("\nEnter question: ").strip()

        if question.lower() == "exit":
            break

        if question:
            search(question)