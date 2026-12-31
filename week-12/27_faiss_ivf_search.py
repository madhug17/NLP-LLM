import faiss
import numpy as np
import chromadb
from pathlib import Path
import time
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
embeddings = np.asarray(
    data["embeddings"],
    dtype="float32"
)
documents = data["documents"]
metadatas = data["metadatas"]
print("Total embeddings:", len(embeddings))
print("Embedding shape:", embeddings.shape)
faiss.normalize_L2(embeddings)
dimension = embeddings.shape[1]
nlist = 100
quantizer = faiss.IndexFlatIP(dimension)
index = faiss.IndexIVFFlat(
    quantizer,
    dimension,
    nlist,
    faiss.METRIC_INNER_PRODUCT
)
# 6. TRAIN IVF INDEX
print("Training IVF index...")
index.train(embeddings)
print("Index trained:", index.is_trained)
index.add(embeddings)
print("Total vectors:", index.ntotal)
# 8. SET NPROBE
index.nprobe = 10
print("IVF index ready!")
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
    scores,indices = index.search(
        query_embedding,
        k=5
    )
    end = time.perf_counter()
    for rank ,idx in enumerate(indices[0]):
        if idx == -1:
            continue
        print(f"\nRank: {rank + 1}")
        print(f"Score: {scores[0][rank]:.4f}")
        print("Metadata:", metadatas[idx])
        print("Document:", documents[idx][:500])
    print(f"\nSearch time: {(end - start) * 1000:.2f} ms")