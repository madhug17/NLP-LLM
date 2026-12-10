
import re

# ==========================================
# 1. LOAD DOCUMENT
# ==========================================

file_path = "../week-3/mini-GPT-training/cleaned_text.txt"

with open(file_path, "r", encoding="utf-8") as file:
    text = file.read()

print("Document loaded!")
print("Total characters:", len(text))


# ==========================================
# 2. SPLIT INTO PARAGRAPHS
# ==========================================

paragraphs = re.split(r"\n\s*\n", text)

paragraphs = [
    paragraph.strip()
    for paragraph in paragraphs
    if paragraph.strip()
]

print("\nTotal paragraphs:", len(paragraphs))


# ==========================================
# 3. GROUP PARAGRAPHS INTO CHUNKS
# ==========================================

chunk_size = 1000

chunks = []
current_chunk = ""

for paragraph in paragraphs:

    if len(paragraph) > chunk_size:

        if current_chunk:
            chunks.append(current_chunk)
            current_chunk = ""

        # Split oversized paragraph into smaller pieces
        for i in range(0, len(paragraph), chunk_size):
            chunks.append(paragraph[i:i + chunk_size])

    elif len(current_chunk) + len(paragraph) + 2 <= chunk_size:

        if current_chunk:
            current_chunk += "\n\n"

        current_chunk += paragraph

    else:

        chunks.append(current_chunk)
        current_chunk = paragraph

if current_chunk:
    chunks.append(current_chunk)


# ==========================================
# 4. DISPLAY RESULTS
# ==========================================

print("\nParagraph Chunking Completed!")

print("Total chunks:", len(chunks))

for i, chunk in enumerate(chunks[:5]):

    print(f"\n========== CHUNK {i + 1} ==========")

    print("Characters:", len(chunk))

    print(chunk[:500])


# ==========================================
# 5. SAVE CHUNKS
# ==========================================

with open(
    "paragraph_chunks.txt",
    "w",
    encoding="utf-8"
) as file:

    for i, chunk in enumerate(chunks):

        file.write(f"\n\n--- CHUNK {i + 1} ---\n\n")
        file.write(chunk)

print("\nChunks saved successfully!")
