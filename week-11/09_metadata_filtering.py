import chromadb
from pathlib import Path
import importlib.util
from sentence_transformers import SentenceTransformer
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR/"chroma_db"
COLLECTION_NAME = "multi_document_chunks"
TOP_K = 10
client = chromadb.PersistentClient(
    path=str(DB_PATH)
)
collection = client.get_collection(
    COLLECTION_NAME
)
print("Total chunks:", collection.count())
model = SentenceTransformer(
    "all-MiniLM-L6-v2",
    device="cpu"
)
print("Model loaded successfully")
def generate_embedding(question):
    embedding = model.encode(
        question,
        normalize_embeddings=True
    )
    return embedding.tolist()
def filtered_retriveval(question,metadata_filter):
    query_embedding = generate_embedding(question)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=TOP_K,
        where=metadata_filter,
        include=[
            "documents", "metadatas", "distances"
        ]
    )
    return results
def display_results(results):
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]
    for i ,(document, metadata, distance) in enumerate(
        zip(documents, metadatas, distances), start=1
    ):
        similarity = 1 - distance
        print(f"\nRank: {i}")
        print(f"Similarity: {similarity:.4f}")
        print("Filename:", metadata.get("filename"))
        print("Page:", metadata.get("page_number"))
        print("Document ID:", metadata.get("document_id"))
        print("Chunk:", metadata.get("chunk_index"))
        print("Text:", document[:300])
if __name__ == "__main__":
    while True:
        question = input("\nEnter question: ")
        if question.lower() in ["exit","stop","quit"]:
            break
        filename = input("Enter PDF filename: ")
        metadata_filter = {
            "filename":filename
        }
        print("\nSearching inside:", filename)
        results = filtered_retriveval(
            question,
            metadata_filter
        )
        display_results(results)