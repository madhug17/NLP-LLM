
import re
import numpy as np

from sentence_transformers import SentenceTransformer


# ==========================================
# 1. LOAD DOCUMENT
# ==========================================

file_path = "../week-3/mini-GPT-training/cleaned_text.txt"

with open(file_path, "r", encoding="utf-8") as file:
    text = file.read()

print("Document loaded!")
print("Total characters:", len(text))


# ==========================================
# 2. SPLIT DOCUMENT INTO SENTENCES
# ==========================================

sentences = re.split(r"(?<=[.!?])\s+", text)

sentences = [
    sentence.strip()
    for sentence in sentences
    if sentence.strip()
]

print("\nTotal sentences:", len(sentences))


# ==========================================
# 3. LOAD MINILM
# ==========================================

print("\nLoading MiniLM...")

embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

print("MiniLM loaded!")


# ==========================================
# 4. GENERATE SENTENCE EMBEDDINGS
# ==========================================

embeddings = embedding_model.encode(
    sentences,
    normalize_embeddings=True,
    batch_size=64,
    show_progress_bar=True
)

print("\nEmbedding shape:", embeddings.shape)


# ==========================================
# 5. CALCULATE ADJACENT SENTENCE SIMILARITY
# ==========================================

similarities = []

for i in range(len(embeddings) - 1):

    similarity = np.dot(
        embeddings[i],
        embeddings[i + 1]
    )

    similarities.append(float(similarity))


# ==========================================
# 6. CREATE SEMANTIC CHUNKS
# ==========================================

threshold = 0.55

max_chunk_chars = 1500

chunks = []

current_chunk = sentences[0]

for i in range(len(similarities)):

    next_sentence = sentences[i + 1]

    similarity = similarities[i]

    combined_size = (
        len(current_chunk) + 1 + len(next_sentence)
    )

    # Start a new chunk if meaning changes
    # or the chunk becomes too large.

    if (
        similarity < threshold
        or combined_size > max_chunk_chars
    ):

        chunks.append(current_chunk)

        current_chunk = next_sentence

    else:

        current_chunk += " " + next_sentence


if current_chunk:
    chunks.append(current_chunk)


# ==========================================
# 7. DISPLAY RESULTS
# ==========================================

print("\nSemantic Chunking Completed!")

print("Similarity threshold:", threshold)

print("Total semantic chunks:", len(chunks))

for i, chunk in enumerate(chunks[:5]):

    print(f"\n========== CHUNK {i + 1} ==========")

    print("Characters:", len(chunk))

    print(chunk[:500])


# ==========================================
# 8. SAVE SEMANTIC CHUNKS
# ==========================================

with open(
    "semantic_chunks.txt",
    "w",
    encoding="utf-8"
) as file:

    for i, chunk in enumerate(chunks):

        file.write(f"\n\n--- CHUNK {i + 1} ---\n\n")

        file.write(chunk)


print("\nSemantic chunks saved successfully!")


# ==========================================
# 9. COMPLETED
# ==========================================

print("\nSEMANTIC CHUNKING COMPLETED!")
