import chromadb
from pathlib import Path
from sentence_transformers import SentenceTransformer
BASE_DIR = Path(__file__).resolve().parent
model = SentenceTransformer("all-MiniLM-L6-v2")

client = chromadb.PersistentClient(
    path=str(BASE_DIR / "chroma_db")
)
collection = client.get_collection(
    name="ramayana_documents"
)
def retrieve(question,top_k=3):
    question_embedding = model.encode(
        question
    ).tolist()
    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"]

    )
    return results
if __name__ == "__main__":
    question = input("enter the question:")
    results = retrieve(question)
    for i in range(len(results["ids"][0])):
        print("\n" + "=" * 40)
        print("Chunk ID:", results["ids"][0][i])
        print("Source:", results["metadatas"][0][i]["source"])
        print("Page:", results["metadatas"][0][i]["page_number"])
        print("Distance:", results["distances"][0][i])
        print("Text:", results["documents"][0][i])