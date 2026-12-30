import faiss
import chromadb
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR.parent/"week-11" / "chroma_db"
COLLECTION_NAME =  "multi_document_chunks"
TOP_K = 5
model = SentenceTransformer(
    "all-MiniLM-L6-v2",
    device="cpu"
)
client = chromadb.PersistentClient(
    path=str(DB_PATH)
)
collection = client.get_collection(
    name=COLLECTION_NAME
)
print("Total chunks:", collection.count())
print("Loading documents and embeddings...")
data = collection.get(
    include=[
        "embeddings",
        "documents",
        "metadatas"
    ]
)
ids = data["ids"]
documents = data["documents"]
metadatas = data["metadatas"]
embeddings = np.asarray(
    data["embeddings"],
    dtype="float32"
)
print("Embedding Shape:", embeddings.shape)
faiss.normalize_L2(embeddings)
dimension = embeddings.shape[1]
index = faiss.IndexFlat(dimension)
index.add(embeddings)
print("Total FAISS vectors:", index.ntotal)
def search(question):
    query_embedding = model.encode(
        [question],
        convert_to_numpy=True
    ).astype("float32")
    faiss.normalize_L2(query_embedding) 
    """
Example: L2 Normalization
Given vector =:
- L2 length (magnitude): sqrt(3^2 + 4^2) = 5
- Normalized vector: [3/5, 4/5] = [0.6, 0.8]
"""

    scores, indices = index.search(
        query_embedding,
        TOP_K
    )# use the cosine there 
    print("\n--- FAISS SEARCH RESULTS ---")
    for i in range(TOP_K):
        idx = indices[0][i]
        if idx == -1:
            continue
        score = scores[0][i]
        print(f"\nRank: {i + 1}")
        print(f"Similarity: {score:.4f}")
        print("Chunk ID:", ids[idx])
        print(
            "Filename:",
            metadatas[idx].get("filename")
        )
        print(
            "Page:",
            metadatas[idx].get("page_number")
        )

        print("Content:", documents[idx])

# ==========================================
# 8. CHAT INTERFACE
# ==========================================

if __name__ == "__main__":

    print("\nFAISS Retrieval Started")

    print("Type 'exit' to stop.")

    while True:

        question = input("\nEnter question: ").strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        search(question)
