import chromadb
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection(name="ramayana_chunks")

query = "Who is Madhu ?"
query_embedding = model.encode(query, normalize_embeddings=True)

results = collection.query(
    query_embeddings=[query_embedding.tolist()],
    n_results=4,
    include=["documents", "metadatas", "distances"],
)

print("\nUSER QUERY:", query)

for i in range(len(results["documents"][0])):
  document = results["documents"][0][i]
  metadata = results["metadatas"][0][i]
  distance = results["distances"][0][i]
  similarity = 1 - distance

  print(f"\n========== RESULT {i + 1} ==========")
  print("Chunk:", metadata["chunk_index"])
  print("Similarity:", round(similarity, 4))
  print("Distance:", round(distance, 4))

  print("\nRetrieved Text:")
  print(document)
