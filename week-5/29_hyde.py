import torch
import chromadb

from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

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

client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = client.get_collection(
    name="ramayana_chunks"
)

print("\nConnected to ChromaDB!")

print("Total documents:", collection.count())

question = input("\nEnter your question: ")

print("\n========== NORMAL VECTOR SEARCH ==========")

question_embedding = embedding_model.encode(
    question,
    normalize_embeddings=True
).tolist()

normal_results = collection.query(
    query_embeddings=[question_embedding],
    n_results=5,
    include=["documents", "distances"]
)

for rank, (chunk_id, document, distance) in enumerate(
    zip(
        normal_results["ids"][0],
        normal_results["documents"][0],
        normal_results["distances"][0]
    ),
    start=1
):
    print(f"\nRank: {rank}")

    print("Chunk ID:", chunk_id)

    print("Cosine Distance:", round(distance, 4))

    print("Document:", document[:500])

print("\n========== HYDE GENERATION ==========")

prompt = f"""
You are writing a hypothetical reference passage for a document
retrieval system.

Write a detailed passage that could appear in a book and contain
information relevant to this question:

Question: {question}

Include relevant people, names, relationships, events and descriptions.

Write approximately 80 to 100 words.

Do not simply repeat the question.
Do not write a short direct answer.
Write only the passage.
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
        max_new_tokens=120,
        num_beams=4,
        do_sample=False
    )

hypothetical_passage = tokenizer.decode(
    outputs[0],
    skip_special_tokens=True
)

print("\nGenerated hypothetical passage:")

print(hypothetical_passage)

print("\n========== HYPOTHETICAL EMBEDDING ==========")

hypothetical_embedding = embedding_model.encode(
    hypothetical_passage,
    normalize_embeddings=True
).tolist()

print("Embedding dimensions:", len(hypothetical_embedding))

print("\n========== HYDE VECTOR SEARCH ==========")

hyde_results = collection.query(
    query_embeddings=[hypothetical_embedding],
    n_results=5,
    include=["documents", "distances"]
)

for rank, (chunk_id, document, distance) in enumerate(
    zip(
        hyde_results["ids"][0],
        hyde_results["documents"][0],
        hyde_results["distances"][0]
    ),
    start=1
):
    print(f"\nRank: {rank}")

    print("Chunk ID:", chunk_id)

    print("Cosine Distance:", round(distance, 4))

    print("Document:", document[:500])

    print("-" * 60)

print("\n========== RETRIEVAL COMPARISON ==========")

normal_ids = normal_results["ids"][0]

hyde_ids = hyde_results["ids"][0]

normal_set = set(normal_ids)

hyde_set = set(hyde_ids)

common_chunks = normal_set.intersection(hyde_set)

print("\nNormal Vector Search:")
print(normal_ids)

print("\nHyDE Search:")
print(hyde_ids)

print("\nCommon chunks:")
print(common_chunks)
print("\nNumber of common chunks:", len(common_chunks))

print("\nNormal-only chunks:")
print(normal_set - hyde_set)

print("\nHyDE-only chunks:")
print(hyde_set - normal_set)

print("\n==========================================")
print("HYDE EXPERIMENT COMPLETED!")
print("==========================================")
