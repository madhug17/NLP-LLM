import chromadb
from pathlib import Path
import importlib.util
from sentence_transformers import SentenceTransformer
BASE_PATH = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "chunking",
    BASE_PATH / "04_metadata_chunking.py"
)
chunking = importlib.util.module_from_spec(spec)
spec.loader.exec_module(chunking)
model = SentenceTransformer("all-MiniLM-L6-v2")
client = chromadb.PersistentClient(
    path=str(BASE_PATH / "chroma_db")
)
collection = client.get_or_create_collection( #- If the collection exists → opens it.  If it doesn't exist → creates a new collection.
    name="ramayana_documents" 
)
def store_chunk(chunks):
    for chunk in chunks:
        embedding = model.encode(
            chunk["text"]
        ).tolist()
        collection.upsert(
            ids=[chunk['chunk_id']],
            documents = [chunk["text"]],
            embeddings= [embedding],
            metadatas = [chunk["metadata"]]
        )
    print("Chunks stored successfully.")
    print("Total stored chunks:", collection.count())
if __name__ == "__main__":

    pages = chunking.extraction.extract_structure()

    chunks = chunking.create_chunks(pages)

    print("Total chunks:", len(chunks))

    store_chunk(chunks)