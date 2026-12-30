
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# ==========================================
# 1. LOAD EMBEDDING MODEL
# ==========================================

model = SentenceTransformer("all-MiniLM-L6-v2")

# ==========================================
# 2. SAMPLE DOCUMENTS
# ==========================================

documents = [
    "Rama's father was King Dasharatha.",
    "Rama's wife was Sita.",
    "Lakshmana was Rama's younger brother.",
    "Hanuman was a devoted follower of Rama.",
    "Rama ruled the kingdom of Ayodhya."
]

# ==========================================
# 3. GENERATE EMBEDDINGS
# ==========================================

embeddings = model.encode(
    documents,
    convert_to_numpy=True
).astype("float32")

print("Embedding Shape:", embeddings.shape)

# ==========================================
# 4. NORMALIZE EMBEDDINGS
# ==========================================

faiss.normalize_L2(embeddings)

# ==========================================
# 5. CREATE FAISS INDEX
# ==========================================

dimension = embeddings.shape[1]
index = faiss.IndexFlatIP(dimension)

# ==========================================
# 6. ADD EMBEDDINGS TO INDEX
# ==========================================

index.add(embeddings)

print("Total Vectors:", index.ntotal)

# ==========================================
# 7. USER QUESTION
# ==========================================

question = input("\nEnter question: ")

# ==========================================
# 8. QUERY EMBEDDING
# ==========================================

query_embedding = model.encode(
    [question],
    convert_to_numpy=True
).astype("float32")

faiss.normalize_L2(query_embedding)

# ==========================================
# 9. SIMILARITY SEARCH
# ==========================================

TOP_K = 3

scores, indices = index.search(
    query_embedding,
    TOP_K
)

# ==========================================
# 10. DISPLAY RESULTS
# ==========================================

print("\n--- FAISS SEARCH RESULTS ---")

for i in range(TOP_K):

    idx = indices[0][i]
    score = scores[0][i]

    print(f"\nRank: {i + 1}")
    print(f"Similarity Score: {score:.4f}")
    print(f"Document: {documents[idx]}")
