#So RRF means combining search rankings using reciprocal rank scores.
import re
import numpy as np
import chromadb

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


# ==========================================
# 1. LOAD EXISTING CHROMADB
# ==========================================

client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_collection(
    name="ramayana_chunks"
)

print("ChromaDB connected!")
print("Total chunks:", collection.count())


# ==========================================
# 2. LOAD ALL DOCUMENTS
# ==========================================

data = collection.get(
    include=["documents", "metadatas"]
)

ids = data["ids"]
documents = data["documents"]

print("Documents loaded:", len(documents))


# ==========================================
# 3. TOKENIZATION FOR BM25
# ==========================================

def tokenize(text):

    text = text.lower()

    words = re.findall(r"\b\w+\b", text)

    return words


tokenized_documents = [
    tokenize(document)
    for document in documents
]


# ==========================================
# 4. CREATE BM25 INDEX
# ==========================================

bm25 = BM25Okapi(tokenized_documents)

print("BM25 index created!")


# ==========================================
# 5. LOAD EMBEDDING MODEL
# ==========================================

embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding model loaded!")


# ==========================================
# 6. USER QUERY
# ==========================================

question = input("\nEnter your question: ")

query_tokens = tokenize(question)


# ==========================================
# 7. BM25 SEARCH
# ==========================================

bm25_scores = bm25.get_scores(query_tokens)

bm25_top_indices = np.argsort(
    bm25_scores
)[::-1][:5]

bm25_results = {}

for rank, index in enumerate(bm25_top_indices, start=1):

    chunk_id = ids[index]

    bm25_results[chunk_id] = rank


# ==========================================
# 8. VECTOR SEARCH
# ==========================================

query_embedding = embedding_model.encode(
    question,
    normalize_embeddings=True
).tolist()

vector_results = collection.query(
    query_embeddings=[query_embedding],
    n_results=5,
    include=["documents", "distances"]
)

vector_ids = vector_results["ids"][0]

vector_rankings = {}

for rank, chunk_id in enumerate(vector_ids, start=1):

    vector_rankings[chunk_id] = rank


# ==========================================
# 9. RECIPROCAL RANK FUSION (RRF)
# ==========================================

rrf_scores = {}

k = 60

all_result_ids = set(
    bm25_results.keys()
).union(
    vector_rankings.keys()
)

for chunk_id in all_result_ids:

    score = 0

    if chunk_id in bm25_results:

        score += 1 / (
            k + bm25_results[chunk_id]
        )

    if chunk_id in vector_rankings:

        score += 1 / (
            k + vector_rankings[chunk_id]
        )

    rrf_scores[chunk_id] = score


# ==========================================
# 10. FINAL HYBRID RESULTS
# ==========================================

ranked_results = sorted(
    rrf_scores.items(),
    key=lambda item: item[1],
    reverse=True
)

print("\n========== HYBRID SEARCH RESULTS ==========")

for final_rank, (chunk_id, score) in enumerate(
    ranked_results[:5],
    start=1
):

    document_index = ids.index(chunk_id)

    print(f"\nFinal Rank: {final_rank}")
    print("Chunk ID:", chunk_id)
    print("RRF Score:", round(score, 5))

    print(
        "BM25 Rank:",
        bm25_results.get(chunk_id, "Not found")
    )

    print(
        "Vector Rank:",
        vector_rankings.get(chunk_id, "Not found")
    )

    print("\nDocument:")
    print(documents[document_index][:500])

    print("-" * 60)
