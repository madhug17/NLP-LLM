import chromadb
from sentence_transformers import SentenceTransformer
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_collection(name="ramayana_chunks")

print("ChromaDB connected!")

model_name = "google/flan-t5-base"

tokenizer = AutoTokenizer.from_pretrained(model_name)

llm = AutoModelForSeq2SeqLM.from_pretrained(model_name)

llm.eval()

print("LLM loaded successfully!")

question = "Who was the prince of Ayodhya?"

query_embedding = embedding_model.encode(question, normalize_embeddings=True)

results = collection.query(
    query_embeddings=[query_embedding.tolist()],
    n_results=4,
    include=["documents", "metadatas", "distances"],
)

retrieved_chunks = results["documents"][0]
metadatas = results["metadatas"][0]
distances = results["distances"][0]

print("\n========== RETRIEVAL ANALYSIS ==========")

for i, chunk in enumerate(retrieved_chunks):
  similarity = 1 - distances[i]

  print(f"\nCHUNK {i + 1}")

  print("Chunk ID:", metadatas[i]["chunk_index"])
  print("Distance:", round(distances[i], 4))
  print("Similarity:", round(similarity, 4))

  print("\nRetrieved Text:")
  print(chunk)

  print("-" * 60)

context = "\n\n".join(retrieved_chunks)

prompt = f"""
You are answering questions about the Ramayana.

Answer the question using only the information
provided in the context.

If the answer is not available in the context,
say that you do not know.

Context:
{context}

Question:
{question}

Answer:
"""

print("\n========== COMPLETE PROMPT ==========")

print(prompt)

inputs = tokenizer(
    prompt, return_tensors="pt", max_length=512, truncation=True
)

print("\nInput IDs:")
print(inputs["input_ids"])

print("\nAttention Mask:")
print(inputs["attention_mask"])

with torch.no_grad():
  output = llm.generate(**inputs, max_new_tokens=100, do_sample=False)

answer = tokenizer.decode(output[0], skip_special_tokens=True)

print("\n==========================================")
print("QUESTION:", question)
print("==========================================")

print("\nRAG ANSWER:")
print(answer)

print("\n========== PROCESS COMPLETED ==========")
