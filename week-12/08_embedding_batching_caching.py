import hashlib
import chromadb
from sentence_transformers import SentenceTransformer

client = chromadb.PersistentClient(path="./chroma_db")
doc_collection = client.get_or_create_collection(name="documents")
cache_collection = client.get_or_create_collection(name="embedding_cache")
model = SentenceTransformer("all-MiniLM-L6-v2")
def get_embedding(text: str) -> list[float]:
    text_id = hashlib.sha256(text.encode("utf-8")).hexdigest()

    cached = cache_collection.get(ids=[text_id], include=["embeddings"])
    if cached["ids"]:
        print("Cache Hit")
        return cached["embeddings"][0]
    print("Cache Miss")
    vector = model.encode(
        text,
        batch_size=32,
        show_progress_bar=False
    ).tolist()

    cache_collection.upsert(
        ids=[text_id],
        embeddings=[vector],
        documents=[text]
    )
    return vector


def retrieval(question: str):
    question_embedding = get_embedding(question)

    response = doc_collection.query(
        query_embeddings=[question_embedding],
        n_results=9,
        include=["documents", "metadatas", "distances"]
    )
    return response
