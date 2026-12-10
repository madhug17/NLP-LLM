
import re
import numpy as np
from pathlib import Path

# ==========================================
# 1. FILE PATHS
# ==========================================

BASE_DIR = Path(".")

document_path = "../week-3/mini-GPT-training/cleaned_text.txt"

files = {
    "Paragraph": "paragraph_chunks.txt",
    "Semantic": "semantic_chunks.txt"
}

# ==========================================
# 2. LOAD ORIGINAL DOCUMENT
# ==========================================

if not Path(document_path).exists():
    raise FileNotFoundError(f"Missing document: {document_path}")

with open(document_path, "r", encoding="utf-8") as file:
    document_text = file.read()

# ==========================================
# 3. RECREATE FIXED-SIZE CHUNKS
# ==========================================

chunk_size = 1000
chunk_overlap = 200
step = chunk_size - chunk_overlap

fixed_chunks = []

for start in range(0, len(document_text), step):
    chunk = document_text[start:start + chunk_size]

    if chunk.strip():
        fixed_chunks.append(chunk)

# ==========================================
# 4. LOAD SAVED TEXT CHUNKS
# ==========================================

def load_text_chunks(filename):

    path = BASE_DIR / filename

    if not path.exists():
        raise FileNotFoundError(f"Missing file: {filename}")

    text = path.read_text(encoding="utf-8")

    chunks = [
        chunk.strip()
        for chunk in re.split(r"\n\s*\n", text)
        if chunk.strip()
    ]

    return chunks


# ==========================================
# 5. COMPARE CHUNKING STRATEGIES
# ==========================================

all_strategies = {
    "Fixed-size": fixed_chunks
}

for strategy, filename in files.items():

    all_strategies[strategy] = load_text_chunks(filename)


# ==========================================
# 6. DISPLAY STATISTICS
# ==========================================

for strategy, chunks in all_strategies.items():

    if not chunks:
        print(f"\n{strategy}: No chunks found!")
        continue

    lengths = [len(chunk) for chunk in chunks]

    print("\n" + "=" * 55)
    print(f"STRATEGY: {strategy}")
    print("=" * 55)

    print("Total chunks:", len(chunks))
    print("Average characters:", round(np.mean(lengths), 2))
    print("Minimum characters:", min(lengths))
    print("Maximum characters:", max(lengths))

    print("\nFirst chunk:")
    print(chunks[0][:500])


# ==========================================
# 7. FINAL COMPARISON TABLE
# ==========================================

print("\n\n========== FINAL COMPARISON ==========")

print(
    f"{'Strategy':<18}"
    f"{'Chunks':<12}"
    f"{'Avg Length':<15}"
    f"{'Min':<10}"
    f"{'Max':<10}"
)

print("-" * 65)

for strategy, chunks in all_strategies.items():

    lengths = [len(chunk) for chunk in chunks]

    print(
        f"{strategy:<18}"
        f"{len(chunks):<12}"
        f"{np.mean(lengths):<15.2f}"
        f"{min(lengths):<10}"
        f"{max(lengths):<10}"
    )

print("\nChunking comparison completed!")
