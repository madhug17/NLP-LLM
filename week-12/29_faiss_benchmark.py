"""
comparing which one is best among (IVF,HNSW,L2) with help of recall 
"""
import faiss
import numpy as np
import chromadb
import time

from pathlib import Path
from sentence_transformers import SentenceTransformer

# ==========================================
# 1. LOAD EMBEDDING MODEL
# ==========================================

print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

# ==========================================
# 2. LOAD CHROMA DATABASE
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
CHROMA_PATH = BASE_DIR.parent / "week-11" / "chroma_db"

client = chromadb.PersistentClient(
    path=str(CHROMA_PATH)
)

collection = client.get_collection(
    name="multi_document_chunks"
)

# ==========================================
# 3. LOAD EMBEDDINGS
# ==========================================

print("Loading embeddings...")

data = collection.get(include=["embeddings"])

embeddings = np.array(
    data["embeddings"],
    dtype="float32"
)

faiss.normalize_L2(embeddings)

dimension = embeddings.shape[1]

print("Total vectors:", len(embeddings))
print("Dimensions:", dimension)

# ==========================================
# 4. FLATIP INDEX
# ==========================================

print("\nBuilding FlatIP...")

start = time.perf_counter()

flat_index = faiss.IndexFlatIP(dimension)
flat_index.add(embeddings)

flat_time = time.perf_counter() - start

# ==========================================
# 5. IVF INDEX
# ==========================================

print("Building IVF...")

start = time.perf_counter()

nlist = 100

quantizer = faiss.IndexFlatIP(dimension)

ivf_index = faiss.IndexIVFFlat(
    quantizer,
    dimension,
    nlist,
    faiss.METRIC_INNER_PRODUCT
)

ivf_index.train(embeddings)
ivf_index.add(embeddings)

ivf_index.nprobe = 10

ivf_time = time.perf_counter() - start

# ==========================================
# 6. HNSW INDEX
# ==========================================

print("Building HNSW...")

start = time.perf_counter()

hnsw_index = faiss.IndexHNSWFlat(
    dimension,
    32,
    faiss.METRIC_INNER_PRODUCT
)

hnsw_index.hnsw.efConstruction = 200
hnsw_index.add(embeddings)

hnsw_index.hnsw.efSearch = 64

hnsw_time = time.perf_counter() - start

# ==========================================
# 7. SAVE INDEXES AND MEASURE SIZE
# ==========================================

indexes = {
    "FlatIP": flat_index,
    "IVF": ivf_index,
    "HNSW": hnsw_index
}

build_times = {
    "FlatIP": flat_time,
    "IVF": ivf_time,
    "HNSW": hnsw_time
}

size_mb = {}

for name, index in indexes.items():

    path = BASE_DIR / f"benchmark_{name}.bin"

    faiss.write_index(index, str(path))

    size_mb[name] = path.stat().st_size / (1024 ** 2)

# ==========================================
# 8. TEST QUESTIONS
# ==========================================

questions = [
    "Who is the father of Ravana?",
    "Who is the wife of Rama?",
    "Who is Hanuman?",
    "Who is the younger brother of Rama?",
    "Where was Rama born?",
    "Who is the father of Rama?",
    "Who kidnapped Sita?",
    "What is the capital of Ayodhya?",
    "Who is Lakshmana?",
    "Who is the mother of Rama?"
]

# ==========================================
# 9. RECALL CALCULATION
# ==========================================

def calculate_recall(exact_ids, predicted_ids):

    exact = set(exact_ids[0])
    predicted = set(predicted_ids[0])

    predicted.discard(-1)

    matches = len(exact.intersection(predicted))

    return matches / len(exact)

# ==========================================
# 10. BENCHMARK SEARCH
# ==========================================

results = {}

k = 5

for name in indexes:

    results[name] = {
        "search_time": [],
        "recall": []
    }

for question in questions:

    query = model.encode(
        [question],
        convert_to_numpy=True
    ).astype("float32")

    faiss.normalize_L2(query)

    # Ground truth
    _, exact_ids = flat_index.search(query, k)

    for name, index in indexes.items():

        start = time.perf_counter()

        _, indices = index.search(query, k)

        end = time.perf_counter()

        recall = calculate_recall(
            exact_ids,
            indices
        )

        results[name]["search_time"].append(
            (end - start) * 1000
        )

        results[name]["recall"].append(recall)

# ==========================================
# 11. FINAL BENCHMARK REPORT
# ==========================================

print("\n========== BENCHMARK REPORT ==========")

for name in indexes:

    avg_time = np.mean(
        results[name]["search_time"]
    )

    avg_recall = np.mean(
        results[name]["recall"]
    ) * 100

    print(f"\nIndex: {name}")
    print(f"Build time: {build_times[name]:.2f} seconds")
    print(f"Search time: {avg_time:.3f} ms")
    print(f"Recall@5: {avg_recall:.2f}%")
    print(f"Index size: {size_mb[name]:.2f} MB")