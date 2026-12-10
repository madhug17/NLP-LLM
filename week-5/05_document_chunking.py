import os

documents_path = "../week-3/mini-GPT-training/cleaned_text.txt"
if not os.path.exists(documents_path):
  raise FileNotFoundError(f"Document not found: {documents_path}")

with open(documents_path, "r", encoding="utf-8") as file:
  document_text = file.read()

print("Document loaded successfully!")
print("Total characters:", len(document_text))

chunk_size = 1000
chunk_overlap = 200

if chunk_size <= 0:
  raise ValueError("Chunk size must be positive!")
if chunk_overlap < 0 or chunk_overlap >= chunk_size:
  raise ValueError("Overlap must be non-negative and smaller than chunk size!")

chunks = []
start = 0
step = chunk_size - chunk_overlap

while start < len(document_text):
  end = start + chunk_size
  chunk = document_text[start:end]
  if chunk.strip():
    chunks.append(chunk)
  start += step

print("\nChunking completed!")
print("Total chunks:", len(chunks))

for i, chunk in enumerate(chunks[:5]):
  print("\n" + "=" * 50)
  print(f"CHUNK {i + 1}")
  print("=" * 50)
  print("Characters:", len(chunk))
  print("Content:\n", chunk)

print("\nOriginal document characters:", len(document_text))
print("Number of chunks:", len(chunks))
print("\nDocument chunking finished!")
