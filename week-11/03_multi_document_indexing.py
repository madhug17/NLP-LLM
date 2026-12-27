import importlib.util
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# 1. Define Base Directory
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

# Path to store the ChromaDB database
DB_PATH = BASE_DIR / "chroma_db"

# Name of the ChromaDB collection
COLLECTION_NAME = "multi_document_chunks"

# Number of chunks to process in each batch
BATCH_SIZE = 64


# --------------------------------------------------
# 2. Load Python Module
# --------------------------------------------------

def load_module(name, path):

    spec = importlib.util.spec_from_file_location(
        name,
        path
    )

    module = importlib.util.module_from_spec(spec)

    spec.loader.exec_module(module)

    return module


# --------------------------------------------------
# 3. Load Multi-Document Chunking Module
# --------------------------------------------------

chunking = load_module(
    "chunking",
    BASE_DIR / "02_multi_document_chunking.py"
)


# --------------------------------------------------
# 4. Load Embedding Model
# --------------------------------------------------

print("Loading embedding model...")

model = SentenceTransformer(
    "all-MiniLM-L6-v2",
    device="cpu"
)

print("Embedding model loaded successfully.")


# --------------------------------------------------
# 5. Initialize ChromaDB
# --------------------------------------------------

client = chromadb.PersistentClient(
    path=str(DB_PATH)
)


# --------------------------------------------------
# 6. Create or Get Collection
# --------------------------------------------------

collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={
        "hnsw:space": "cosine"
    }
)


# --------------------------------------------------
# 7. Multi-Document Indexing Function
# --------------------------------------------------

def index_documents():

    # Use the already loaded chunking module
    chunker = chunking

    # Load PDF loader module
    loader = chunker.load_pdf_loader()

    # Load all PDF documents
    print("\nLoading all PDF documents...")

    pages = loader.load_all_pdfs()

    # Check whether any pages were extracted
    if not pages:
        print("No PDF pages found.")
        return

    print(f"Total pages extracted: {len(pages)}")

    # --------------------------------------------------
    # 8. Generate Chunks
    # --------------------------------------------------

    print("\nCreating document chunks...")

    chunks = chunker.chunk_documents(pages)

    # Check whether chunks were generated
    if not chunks:
        print("No chunks generated.")
        return

    print(f"Total chunks generated: {len(chunks)}")

    # --------------------------------------------------
    # 9. Batch Processing
    # --------------------------------------------------

    print("\nGenerating embeddings and indexing...")

    for i in range(0, len(chunks), BATCH_SIZE):

        batch = chunks[i:i + BATCH_SIZE]

        # Extract chunk IDs
        ids = [
            chunk["chunk_id"]
            for chunk in batch
        ]

        # Extract chunk text
        texts = [
            chunk["text"]
            for chunk in batch
        ]

        # Extract metadata for every chunk
        metadatas = [
            {
                "document_id": chunk["document_id"],
                "filename": chunk["filename"],
                "page_number": chunk["page_number"],
                "chunk_index": chunk["chunk_index"]
            }
            for chunk in batch
        ]

        # --------------------------------------------------
        # 10. Generate Embeddings
        # --------------------------------------------------

        embeddings = model.encode(
            texts,
            batch_size=32,
            show_progress_bar=False,
            convert_to_numpy=True
        ).tolist()

        # --------------------------------------------------
        # 11. Store Data in ChromaDB
        # --------------------------------------------------

        # Upsert inserts new chunks or updates existing chunks
        # when the same chunk ID already exists.

        collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas
        )

        # Display indexing progress
        processed = min(i + BATCH_SIZE, len(chunks))

        print(
            f"Indexed: {processed}/{len(chunks)} chunks"
        )

    # --------------------------------------------------
    # 12. Display Final Database Information
    # --------------------------------------------------

    print("\n----------------------------------")
    print("Multi-document indexing completed.")
    print("----------------------------------")

    print(f"Collection name: {COLLECTION_NAME}")

    print(f"Total stored chunks: {collection.count()}")

    print(f"Database location: {DB_PATH}")


# --------------------------------------------------
# 13. Main Execution
# --------------------------------------------------

if __name__ == "__main__":

    index_documents()