import re
import chromadb
import numpy as np
import torch
from sentence_transformers import SentenceTransformer,CrossEncoder
from rank_bm25 import BM25Okapi
client = chromadb.PersistentClient(
    path= "./chroma_db"
)
collection = client.get_collection(
    name ="ramayana_chunks"
)
print("ChromaDB connected!")
print("Total chunks:", collection.count())
data = collection.get(
    include=["documents"]
)
ids = data["ids"]
documents = data["documents"]
document_lookup = dict(zip(ids, documents))
def tokenize(text):
    text = text.lower()
    words = re.findall(r"\b\w+\b", text)
    return words
tokenized_documents = [
    tokenize(document)
    for document in documents
]
bm25 = BM25Okapi(tokenized_documents)
print("BM25 index created!")
embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)
print("Embedding model loaded!")
reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)
print("Reranker model loaded!")
question = input("\nEnter your question: ")
query_tokens = tokenize(question)
bm25_scores = bm25.get_scores(query_tokens)
bm25_indices = np.argsort(
    bm25_scores
)[::-1][:10]
bm25_results = {
    ids[index]: rank
    for rank, index in enumerate(
        bm25_indices, start=1
    )
}
query_embedding = embedding_model.encode(
    question,
    normalize_embeddings=True
).tolist()
vector_results = collection.query(
    query_embeddings=[query_embedding],
    n_results=10,
    include=["documents"]
)
vector_ids = vector_results["ids"][0]
vector_rankings = {
    chunk_id:rank
    for rank , chunk_id in enumerate(
        vector_ids,start=1
    )
}
k = 60
all_ids = (
    set(bm25_results.keys()) |
    set(vector_rankings.keys())
)
rrf_scores = {}
for chunk_id in all_ids:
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

hybrid_ranked = sorted(
    rrf_scores.items(),
    key=lambda x:x[1],
    reverse=True
)
candidate_ids = [
    chunk_id
    for chunk_id, score in hybrid_ranked[:10]
]
candidate_documents = [
    document_lookup[chunk_id]
    for chunk_id in candidate_ids
]
print("\nHybrid Search completed!")
print("Candidates selected:", len(candidate_ids))
pairs = [
    [question, document]
    for document in candidate_documents
]
rerank_scores = reranker.predict(pairs)
reranked_results = sorted(
    zip(
        candidate_ids,
        candidate_documents,
        rerank_scores
    ),
    key=lambda x: x[2],
    reverse=True
)
for rank, (chunk_id, score) in enumerate(
    hybrid_ranked[:5],
    start=1
):

    print(f"\nRank: {rank}")
    print("Chunk ID:", chunk_id)
    print("RRF Score:", round(score, 5))

print("\n========== RERANKED RESULTS ==========")

for rank, (chunk_id, document, score) in enumerate(
    reranked_results[:5],
    start=1
):
    print(f"\nFinal Rank: {rank}")
    print("Chunk ID:", chunk_id)
    print("Reranking Score:", round(float(score), 4))
    print("\nDocument:")
    print(document[:500])
    print("-" * 60)
print("\nRERANKING COMPLETED!")
