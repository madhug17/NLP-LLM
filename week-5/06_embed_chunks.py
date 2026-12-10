import os
from sentence_transformers import SentenceTransformer

document_path = "../week-3/mini-GPT-training/cleaned_text.txt"
if not os.path.exists(document_path):
  raise FileNotFoundError(f"Document not found: {document_path}")

with open(document_path, "r", encoding="utf-8") as file:
  document_text = file.read()

print("Document loaded!")
print("Total characters:", len(document_text))

chunk_size = 1000
chunk_overlap = 200
chunks = []
step = chunk_size - chunk_overlap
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
# this will generate the embedding from the model 
chunk_embeddings = model.encode(
    chunks, 
    convert_to_tensor=True,
    normalize_embeddings=True,
    show_progress_bar=True,
)

print("\nAll chunk embeddings generated!")
print("\nEmbedding Information")
print("-----------------------------")
print("Number of chunks:", len(chunks))
print("Embedding shape:", chunk_embeddings.shape)
print("Dimensions per chunk:", chunk_embeddings.shape[1])

print("\nFirst chunk:")
print(chunks[0])

print("\nFirst chunk embedding:")
print(chunk_embeddings[0])

print("\nFirst chunk embedding shape:")
print(chunk_embeddings[0].shape)

print("\nFirst 10 embedding values:")
print(chunk_embeddings[0][:10])

print("\nChunk embedding process completed!")
