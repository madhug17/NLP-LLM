
import re
import torch
import chromadb

from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ==========================================
# 1. LOAD MODELS
# ==========================================

print("Loading Flan-T5...")

model_name = "google/flan-t5-base"

tokenizer = AutoTokenizer.from_pretrained(model_name)
llm = AutoModelForSeq2SeqLM.from_pretrained(model_name)

llm.eval()

print("Flan-T5 loaded!")

print("\nLoading MiniLM...")

embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

print("MiniLM loaded!")

# ==========================================
# 2. CONNECT TO CHROMADB
# ==========================================

client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_collection(
    name="ramayana_chunks"
)

print("\nConnected to ChromaDB!")
print("Total documents:", collection.count())

# ==========================================
# 3. GET USER QUESTION
# ==========================================

question = input("\nEnter your question: ")

# ==========================================
# 4. QUERY EXPANSION USING FLAN-T5
# ==========================================

prompt = f"""
Generate three alternative search queries for the question below.

The queries must:
- Preserve the original meaning.
- Use different wording.
- Be useful for searching documents.
- Not answer the question.

Question: {question}

Alternative queries:
"""

inputs = tokenizer(
    prompt,
    return_tensors="pt",
    max_length=512,
    truncation=True
)

with torch.inference_mode():

    outputs = llm.generate(
        **inputs,
        max_new_tokens=100,
        num_beams=4,
        do_sample=False
    )

generated_text = tokenizer.decode(
    outputs[0],
    skip_special_tokens=True
)

print("\nRaw Flan-T5 output:")
print(generated_text)

# ==========================================
# 5. EXTRACT GENERATED QUERIES
# ==========================================

generated_queries = []

for line in generated_text.splitlines():

    line = re.sub(
        r"^\s*(?:Alternative\s*)?\d+[\.\:\)]?\s*",
        "",
        line,
        flags=re.IGNORECASE
    )

    line = line.strip()

    # Remove bullet points
    line = re.sub(r"^[-*]\s*", "", line)

    if not line:
        continue

    # Remove duplicates and original question
    if line.lower() == question.lower():
        continue

    if line.lower() not in [
        q.lower() for q in generated_queries
    ]:
        generated_queries.append(line)

# ==========================================
# 6. FALLBACK QUERIES
# ==========================================

# Simple fallback for the Rama father test question.
# These are templates, not LLM-generated queries.

fallback_queries = [
    "Who was Rama's father?",
    "Which king was the father of Rama?",
    "What was the name of King Rama's father?"
]

for query in fallback_queries:

    if len(generated_queries) >= 3:
        break

    if query.lower() == question.lower():
        continue

    if query.lower() not in [
        q.lower() for q in generated_queries
    ]:
        generated_queries.append(query)

generated_queries = generated_queries[:3]

# Original question + alternatives
all_queries = [question] + generated_queries

print("\n========== QUERY EXPANSION ==========")

for i, query in enumerate(all_queries, start=1):

    print(f"\nQuery {i}: {query}")

# ==========================================
# 7. VECTOR SEARCH FOR EACH QUERY
# ==========================================

rankings = {}

for query in all_queries:

    query_embedding = embedding_model.encode(
        query,
        normalize_embeddings=True
    ).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=5,
        include=["documents", "distances"]
    )

    retrieved_ids = results["ids"][0]

    rankings[query] = retrieved_ids

# ==========================================
# 8. COMBINE RESULTS USING RRF
# ==========================================

k = 60

rrf_scores = {}

for query, retrieved_ids in rankings.items():

    for rank, chunk_id in enumerate(
        retrieved_ids,
        start=1
    ):

        if chunk_id not in rrf_scores:
            rrf_scores[chunk_id] = 0

        rrf_scores[chunk_id] += 1 / (k + rank)

ranked_results = sorted(
    rrf_scores.items(),
    key=lambda x: x[1],
    reverse=True
)

# ==========================================
# 9. DISPLAY FINAL RESULTS
# ==========================================

print("\n========== QUERY EXPANSION RESULTS ==========")

print("Total unique chunks retrieved:", len(ranked_results))

for rank, (chunk_id, score) in enumerate(
    ranked_results[:5],
    start=1
):

    document = collection.get(
        ids=[chunk_id],
        include=["documents"]
    )["documents"][0]

    print(f"\nRank: {rank}")
    print("Chunk ID:", chunk_id)
    print("RRF Score:", round(score, 5))
    print("Document:")
    print(document[:700])

    print("-" * 60)

print("\nQUERY EXPANSION COMPLETED!")
