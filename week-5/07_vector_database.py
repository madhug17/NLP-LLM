import os
import chromadb
from sentence_transformers import SentenceTransformer

document_path = "../week-3/mini-GPT-training/cleaned_text.txt"
if not os.path.exists(document_path):
  raise FileNotFoundError(f"Document not found: {document_path}")

with open(document_path, "r", encoding="utf-8") as file:
  document_text = file.read()

if not document_text.strip():
  raise ValueError("Document is empty!")

print("Document loaded successfully!")
print("Total characters:", len(document_text))

chunk_size = 1000
chunk_overlap = 200
step = chunk_size - chunk_overlap
chunks = []
start = 0

while start < len(document_text):
  end = start + chunk_size
  chunk = document_text[start:end]
  if chunk.strip():
    chunks.append(chunk)
  start += step

print("\nTotal chunks:", len(chunks))

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
print("\nEmbedding model loaded!")

chunk_embeddings = model.encode(
    chunks,
    convert_to_tensor=True,
    normalize_embeddings=True,
    show_progress_bar=True,
)
print("\nEmbeddings generated!")
print("Embedding shape:", chunk_embeddings.shape)

client = chromadb.PersistentClient(path="./chroma_db") # creating or connecting to Chromodb 
print("\nChromaDB client created!")

collection = client.get_or_create_collection(
    name="ramayana_chunks", configuration={"hnsw": {"space": "cosine"}}
)
print("Collection created or loaded!")

ids = [f"ramayana-chunk-{i}" for i in range(len(chunks))]
embeddings_list = chunk_embeddings.cpu().tolist()

metadatas = [
    {
        "source": "cleaned_text.txt",
        "chunk_index": i,
        "start_character": i * step,
        "end_character": i * step + len(chunks[i]),
    }
    for i in range(len(chunks))
]

batch_size = 500
for i in range(0, len(chunks), batch_size):
  batch_end = min(i + batch_size, len(chunks))
  collection.upsert(
      ids=ids[i:batch_end],
      embeddings=embeddings_list[i:batch_end],
      documents=chunks[i:batch_end],
      metadatas=metadatas[i:batch_end],
  )

print("\nDatabase Information")
print("----------------------------")
print("Collection name:", collection.name)
print("Total stored records:", collection.count())

stored_data = collection.get(limit=2, include=["documents", "metadatas"])

print("\nFirst two stored records:")
for i in range(len(stored_data["ids"])):
  print("\nID:", stored_data["ids"][i])
  print("Document:")
  print(stored_data["documents"][i])
  print("Metadata:")
  print(stored_data["metadatas"][i])

print("\nVector database storage completed!")
