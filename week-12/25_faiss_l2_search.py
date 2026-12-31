import faiss
import chromadb
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR.parent / "week-11" / "chroma_db"
COLLECTION_NAME = "multi_document_chunks"
TOP_K = 5
print("Loading embedding model...")
model = SentenceTransformer(
    "all-MiniLM-L6-v2",
    device="cpu"
)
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
faiss.normalize_L2(embeddings)
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension) # IndexFlatL2 means using the stright line if we use the faiss.IndexFlatIP Cosine 
index.add(embeddings)
print("Total FAISS vectors:", index.ntotal)
# 6. SEARCH FUNCTION
def search(question):
    qeury_embedding = model.encode(
        [question],
        convert_to_numpy=True
    ).astype("float32")
    faiss.normalize_L2(qeury_embedding)
    distances,indices = index.search(
        qeury_embedding,
        TOP_K
    )
    print("\n--- FAISS L2 SEARCH RESULTS ---")
    for i, idx in enumerate(indices[0]):
        if idx == -1:
            continue
        print(f"\nRank: {i + 1}")
        print(f"L2 Distance: {distances[0][i]:.4f}")
        print("Chunk ID:", ids[idx])
        print("Filename:", metadatas[idx].get("filename"))
        print("Page:", metadatas[idx].get("page_number"))
        print("Content:", documents[idx])
if __name__ == "__main__":
    print("\nFAISS L2 Retrieval Started")
    print("Type 'exit' to stop.")
    while True:

        question = input("\nEnter question: ").strip()
        if question.lower() == "exit":
            break

        if question:
            search(question)