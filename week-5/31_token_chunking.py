from transformers import AutoTokenizer
file_path = "../week-3/mini-GPT-training/cleaned_text.txt"
with open(file_path, "r", encoding="utf-8") as file:
    text = file.read()
print("Document loaded!")
print("Total characters:", len(text))
tokenizer = AutoTokenizer.from_pretrained(
    "google/flan-t5-base"
)
print("\nTokenizer loaded!")
tokens = tokenizer.encode(
    text,
    add_special_tokens=False
)
print("Total tokens:", len(tokens))
chunk_size = 256
overlap = 32
token_chunks = []
step = chunk_size - overlap
for i in range(0, len(tokens), step):
    chunk = tokens[i:i + chunk_size]
    if not chunk:
        break
    token_chunks.append(chunk)
chunks = []
for token_chunk in token_chunks:
    decoded_text = tokenizer.decode(
        token_chunk,
        skip_special_tokens=True
    )
    chunks.append(decoded_text)
print("\nToken Chunking Completed!")
print("Total chunks:", len(chunks))
for i, (token_chunk, chunk) in enumerate(
    zip(token_chunks[:5], chunks[:5])
):
    print(f"\n========== CHUNK {i + 1} ==========")
    print("Token count:", len(token_chunk))
    print("Character count:", len(chunk))
    print(chunk[:500])
with open(
    "token_chunks.txt",
    "w",
    encoding="utf-8"
) as file:
    for i, chunk in enumerate(chunks):
        file.write(f"\n\n--- CHUNK {i + 1} ---\n\n")
        file.write(chunk)
print("\nToken chunks saved successfully!")
