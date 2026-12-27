import chromadb
from pathlib import Path
from sentence_transformers import SentenceTransformer
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR/"chroma_db"
COLLECTION_NAME = "multi_document_chunks"
TOP_K = 10
SIMILARITY_THRESHOLD = 0.70
print("Loading embedding model...")
model = SentenceTransformer(
    "all-MiniLM-L6-v2",
    device="cpu"
)
print("Embedding model loaded successfully.")
client = chromadb.PersistentClient(
    path=str(DB_PATH)
)
collection = client.get_collection(
    name=COLLECTION_NAME
)
def retrieve_chunks(question):
    question_embedding= model.encode(
        question,
        convert_to_numpy=True
    ).tolist()
    results = collection.query(
    query_embeddings=[question_embedding],
    n_results=TOP_K,
    include=["documents", "metadatas", "distances"]
)
    return results
def display_results(results):
    filterd_chunks = []
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]
    for i in range(len(documents)):
        # Convert cosine distance into similarity
        similarity = 1 - distances[i]
        if similarity >= SIMILARITY_THRESHOLD:
            filterd_chunks.append({
                "text": documents[i],
                "metadata": metadatas[i],
                "similarity": similarity
            }
            )
    if not filterd_chunks:
        print("No sufficiently relevant chunks found.")
        return
    print("Total filtered chunks:", len(filterd_chunks))
    for i, chunk in enumerate(filterd_chunks):
        print("\n" + "=" * 60)
        print("chunk:",i+1)
        print("Similarity:", round(chunk["similarity"], 4))
        print("Metadata:", chunk["metadata"])
        print("Content:", chunk["text"])
    return filterd_chunks
def main():
    while True:
        question = input("Enter the question:").strip()
        if question.lower() in ("exit","stop"):
            break
        if not question.strip():
            continue
        results = retrieve_chunks(question)
        display_results(results)
if __name__ == "__main__":
    main()