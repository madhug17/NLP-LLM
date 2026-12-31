"""
User Question
      ↓
Question Classification
      ↓
Document Routing
      ↓
Query Decomposition
      ↓
  Hybrid Retrieval
   ├── FAISS HNSW (Vector Search)
   └── BM25 (Keyword Search)
      ↓
     RRF
      ↓
Cross Encoder Reranking
      ↓
Gemini Answer Generation
      ↓
Hallucination Verification
      ↓
Final Answer
"""
import importlib.util
import faiss
import numpy as np
import time
from pathlib import Path

# ==========================================
# 1. LOAD EXISTING WEEK 11 AGENT
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

AGENT_PATH = (
    BASE_DIR.parent
    / "week-11"
    / "17_final_multi_document_agent.py"
)

spec = importlib.util.spec_from_file_location(
    "multi_document_agent",
    AGENT_PATH
)

agent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agent)

# ==========================================
# 2. LOAD EMBEDDINGS FROM CHROMA
# ==========================================

print("\nLoading embeddings for FAISS...")
data = agent.collection.get(
    include=["embeddings", "documents", "metadatas"]
)
embeddings = np.array(
    data["embeddings"],
    dtype="float32"
)

faiss.normalize_L2(embeddings)
chunk_ids = data["ids"]
documents = data["documents"]
metadatas = data["metadatas"]

dimension = embeddings.shape[1]

print("Total vectors:", len(embeddings))
print("Dimensions:", dimension)

# ==========================================
# 3. CREATE FAISS HNSW INDEX
# ==========================================

M = 32

faiss_index = faiss.IndexHNSWFlat(
    dimension,
    M,
    faiss.METRIC_INNER_PRODUCT
)

faiss_index.hnsw.efConstruction = 200

print("\nBuilding HNSW index...")

start = time.perf_counter()

faiss_index.add(embeddings)

print(
    f"Build time: "
    f"{time.perf_counter() - start:.2f}s"
)

faiss_index.hnsw.efSearch = 64
print("FAISS HNSW ready!")

# ==========================================
# 4. FAISS VECTOR RETRIEVAL
# ==========================================

def faiss_retrieval(question, filenames):
    query = agent.embedding_model.encode(
        [question],
        convert_to_numpy=True
    ).astype("float32")

    faiss.normalize_L2(query)

    chunks = []

    # Retrieve extra candidates because
    # document routing filters filenames.

    search_k = min(
        agent.TOP_K * 5,
        faiss_index.ntotal
    )

    while search_k > 0:
        scores, indices = faiss_index.search(
            query,
            search_k
        )

        chunks = []

        for score, idx in zip(
            scores[0],
            indices[0]
        ):

            if idx == -1:
                continue

            metadata = metadatas[idx]

            # Respect document routing
            if metadata["filename"] not in filenames:
                continue

            chunks.append({
                "id": chunk_ids[idx],
                "text": documents[idx],
                "metadata": metadata,
                "similarity": float(score)
            })

            if len(chunks) >= agent.TOP_K:
                break

        # Expand search if filtering removed
        # too many results.

        if (
            len(chunks) >= agent.TOP_K
            or search_k == faiss_index.ntotal
        ):
            break

        search_k = min(
            search_k * 2,
            faiss_index.ntotal
        )

    return chunks

# ==========================================
# 5. REPLACE CHROMA VECTOR RETRIEVAL
# ==========================================

agent.vector_retrieval = faiss_retrieval

print("FAISS hybrid retrieval enabled!")

# ==========================================
# 6. START AGENT
# ==========================================

if __name__ == "__main__":

    agent.main()