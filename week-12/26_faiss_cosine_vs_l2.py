import faiss
import chromadb
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR.parent / "week-11" / "chroma_db"

COLLECTION_NAME = "multi_document_chunks"
TOP_K = 5

# ==========================================
# 2. LOAD EMBEDDING MODEL
# ==========================================

print("Loading embedding model...")

model = SentenceTransformer(
    "all-MiniLM-L6-v2",
    device="cpu"
)

# ==========================================
# 3. LOAD CHROMADB DATA
# ==========================================

client = chromadb.PersistentClient(path=str(DB_PATH))
collection = client.get_collection(name=COLLECTION_NAME)

data = collection.get(
    include=["embeddings", "documents", "metadatas"]
)

ids = data["ids"]
documents = data["documents"]
metadatas = data["metadatas"]

embeddings = np.asarray(
    data["embeddings"],
    dtype="float32"
)

print("Embedding Shape:", embeddings.shape)

# ==========================================
# 4. NORMALIZE EMBEDDINGS
# ==========================================

faiss.normalize_L2(embeddings)

# ==========================================
# 5. CREATE BOTH FAISS INDEXES
# ==========================================

dimension = embeddings.shape[1]

# Cosine similarity using normalized vectors
index_cosine = faiss.IndexFlatIP(dimension)

# Squared Euclidean distance
index_l2 = faiss.IndexFlatL2(dimension)

# Add embeddings to both indexes
index_cosine.add(embeddings)
index_l2.add(embeddings)

print("Total Cosine Vectors:", index_cosine.ntotal)
print("Total L2 Vectors:", index_l2.ntotal)

# ==========================================
# 6. SEARCH FUNCTION
# ==========================================

def search(question):

    query_embedding = model.encode(
        [question],
        convert_to_numpy=True
    ).astype("float32")

    faiss.normalize_L2(query_embedding)

    # Cosine similarity search
    cosine_scores, cosine_indices = index_cosine.search(
        query_embedding,
        TOP_K
    )

    # L2 distance search
    l2_distances, l2_indices = index_l2.search(
        query_embedding,
        TOP_K
    )

    print("\n--- COSINE VS L2 COMPARISON ---")

    for i in range(TOP_K):

        cosine_idx = cosine_indices[0][i]
        l2_idx = l2_indices[0][i]

        if cosine_idx == -1 or l2_idx == -1:
            continue

        print(f"\nRank: {i + 1}")

        print(f"Cosine Score: {cosine_scores[0][i]:.4f}")
        print("Cosine Chunk:", ids[cosine_idx])

        print(f"L2 Distance: {l2_distances[0][i]:.4f}")
        print("L2 Chunk:", ids[l2_idx])

        print("Same Chunk:", cosine_idx == l2_idx)

        if cosine_idx == l2_idx:

            print("Filename:", metadatas[cosine_idx].get("filename"))
            print("Page:", metadatas[cosine_idx].get("page_number"))
            print("Content:", documents[cosine_idx])

# ==========================================
# 7. CHAT INTERFACE
# ==========================================

if __name__ == "__main__":

    print("\nFAISS Comparison Started")
    print("Type 'exit' to stop.")

    while True:

        question = input("\nEnter question: ").strip()

        if question.lower() == "exit":
            break

        if question:
            search(question)