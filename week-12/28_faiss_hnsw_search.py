import time
import faiss
import numpy as np
import chromadb
from pathlib import Path
from sentence_transformers import SentenceTransformer
print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")
BASE_DIR = Path(__file__).resolve().parent
CHROMA_PATH = BASE_DIR.parent / "week-11" / "chroma_db"
client = chromadb.PersistentClient(
    path=str(CHROMA_PATH)
)
collection = client.get_collection(
    name="multi_document_chunks"
)
print("Loading dataset...")
data = collection.get(
    include=["embeddings", "documents", "metadatas"]
)
embeddings = np.array(
    data["embeddings"],
    dtype="float32"
)
documents = data["documents"]
metadatas = data["metadatas"]
print("Total embeddings:", len(embeddings))
print("Embedding shape:", embeddings.shape)
faiss.normalize_L2(embeddings)
dimension = embeddings.shape[1]
M = 32
index = faiss.IndexHNSWFlat(
    dimension,
    M,
    faiss.METRIC_INNER_PRODUCT
)
# 6. GRAPH CONSTRUCTION
index.hnsw.efConstruction = 200
print("Building HNSW graph...")
start = time.perf_counter()
index.add(embeddings) # it will create the .bin man 
end = time.perf_counter()
print("Total vectors:", index.ntotal)
print(f"Index build time: {end - start:.2f} seconds")
# 7. SET SEARCH PARAMETER
index.hnsw.efSearch = 64

print("HNSW index ready!")
while True:

    question = input("\nEnter question: ")

    if question.lower() == "exit":
        break

    query_embedding = model.encode(
        [question],
        convert_to_numpy=True
    ).astype("float32")

    faiss.normalize_L2(query_embedding)

    start = time.perf_counter()

    scores, indices = index.search(
        query_embedding,
        k=5
    )

    end = time.perf_counter()

    print("\n--- SEARCH RESULTS ---")

    for rank, idx in enumerate(indices[0]):

        if idx == -1:
            continue

        print(f"\nRank: {rank + 1}")
        print(f"Score: {scores[0][rank]:.4f}")
        print("Metadata:", metadatas[idx])
        print("Document:", documents[idx][:500])

    print(f"\nSearch time: {(end - start) * 1000:.2f} ms")