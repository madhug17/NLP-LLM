"""
File Change Detection & Indexing Logic (SHA-256)
Scenario: A new file is uploaded with an existing filename.
Filename: ramayana.pdf
Old hash: a1b2c3
New hash: x7y8z9
↓
Hashes are different
↓
Update document in ChromaDB ✅
How It Works:
1. New File: If the file does not exist in ChromaDB, generate its embeddings and add it.
2. Unchanged File: If both the filename and SHA-256 hash match an existing entry, skip it to save processing time.
3. Modified Content (Same Filename): Relying only on filenames fails if a file's content is updated under the same name. Using a SHA-256 hash creates a unique content fingerprint—if the hash changes, the old chunks are replaced with the updated embeddings.
"""
import hashlib
import sqlite3
import chromadb
import pymupdf

from pathlib import Path
from sentence_transformers import SentenceTransformer

# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DOCUMENTS_DIR = BASE_DIR / "documents"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# ==========================================
# 2. LOAD EMBEDDING MODEL
# ==========================================

print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

# ==========================================
# 3. CONNECT TO CHROMADB
# ==========================================

client = chromadb.PersistentClient(
    path=str(BASE_DIR / "incremental_chroma_db")
)

collection = client.get_or_create_collection(
    name="incremental_documents"
)

# ==========================================
# 4. SQLITE DOCUMENT REGISTRY
# ==========================================

conn = sqlite3.connect(
    BASE_DIR / "document_registry.db"
)

cursor = conn.cursor()

cursor.execute("""
    CREATE TABLE IF NOT EXISTS documents (
        filename TEXT PRIMARY KEY,
        file_hash TEXT NOT NULL
    )
""")

conn.commit()

# ==========================================
# 5. GENERATE FILE HASH
# ==========================================

def get_file_hash(file_path):

    with open(file_path, "rb") as file:
        return hashlib.sha256(file.read()).hexdigest()

# ==========================================
# 6. CHECK DOCUMENT STATUS
# ==========================================

def check_file_status(file_path):

    filename = file_path.name
    current_hash = get_file_hash(file_path)

    cursor.execute(
        "SELECT file_hash FROM documents WHERE filename = ?",
        (filename,)
    )

    result = cursor.fetchone()

    if result is None:
        return "NEW"

    elif result[0] == current_hash:
        return "UNCHANGED"

    else:
        return "MODIFIED"

# ==========================================
# 7. SAVE FILE HASH
# ==========================================

def save_file_hash(file_path, file_hash):
    cursor.execute("""
        INSERT OR REPLACE INTO documents
        (filename, file_hash)
        VALUES (?, ?)
    """, (file_path.name, file_hash))
    conn.commit()

# ==========================================
# 8. EXTRACT PDF TEXT
# ==========================================

def extract_pdf(file_path):

    pages = []

    with pymupdf.open(file_path) as pdf:

        for page in pdf:

            text = page.get_text().strip()

            if text:
                pages.append({
                    "page": page.number + 1,
                    "text": text
                })

    return pages

# ==========================================
# 9. CHUNK DOCUMENT
# ==========================================

def chunk_document(pages):

    chunks = []

    for page in pages:

        text = page["text"]

        start = 0

        while start < len(text):

            end = start + CHUNK_SIZE

            chunk = text[start:end]

            chunks.append({
                "text": chunk,
                "page": page["page"]
            })

            if end >= len(text):
                break

            start += CHUNK_SIZE - CHUNK_OVERLAP

    return chunks

# ==========================================
# 10. DELETE OLD DOCUMENT CHUNKS
# ==========================================

def delete_old_chunks(filename):

    collection.delete(
        where={"filename": filename}
    )

    print("Old chunks deleted.")

# ==========================================
# 11. GENERATE AND STORE EMBEDDINGS
# ==========================================

def store_chunks(file_path, chunks):

    filename = file_path.name

    for start in range(0, len(chunks), 32):

        batch = chunks[start:start + 32]

        texts = [chunk["text"] for chunk in batch]

        embeddings = model.encode(
            texts,
            batch_size=32,
            show_progress_bar=False
        ).tolist()

        ids = [
            f"{filename}_{start + i}"
            for i in range(len(batch))
        ]

        metadata = [
            {
                "filename": filename,
                "page": chunk["page"]
            }
            for chunk in batch
        ]

        collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadata
        )

    print(f"Stored {len(chunks)} chunks.")

# ==========================================
# 12. INCREMENTAL INGESTION
# ==========================================

def process_document(file_path):

    current_hash = get_file_hash(file_path)
    status = check_file_status(file_path)

    print(f"\nDocument: {file_path.name}")
    print(f"Status: {status}")

    if status == "UNCHANGED":

        print("Document unchanged. Skipping.")
        return

    # Extract and chunk before deleting old data

    pages = extract_pdf(file_path)
    chunks = chunk_document(pages)

    if not chunks:
        print("No text extracted. Skipping.")
        return

    if status == "MODIFIED":

        print("Updating modified document...")

        delete_old_chunks(file_path.name)

    elif status == "NEW":

        print("Indexing new document...")

    store_chunks(file_path, chunks)

    # Save hash only after successful indexing

    save_file_hash(file_path, current_hash)

    print("Indexing completed successfully.")

# ==========================================
# 13. PROCESS ALL PDF DOCUMENTS
# ==========================================

if __name__ == "__main__":

    DOCUMENTS_DIR.mkdir(exist_ok=True)

    for file_path in sorted(DOCUMENTS_DIR.glob("*.pdf")):

        try:
            process_document(file_path)

        except Exception as e:
            print(f"Error processing {file_path.name}: {e}")

    print("\nTotal ChromaDB chunks:", collection.count())

    conn.close()