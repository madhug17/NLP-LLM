import chromadb
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

client = chromadb.PersistentClient(
    path=str(BASE_DIR / "chroma_db")
)

collection = client.get_collection(
    name="ramayana_documents"
)

print("Total chunks:", collection.count())

results = collection.get(
    limit=5,
    include=["documents", "metadatas", "embeddings"]
)
for i in range(len(results["ids"])):

    print("\n" + "=" * 40)

    print("Chunk ID:", results["ids"][i])

    print("Metadata:", results["metadatas"][i])

    print("Text:", results["documents"][i][:300])

    print("Embedding dimensions:", len(results["embeddings"][i]))

    print("Embedding preview:", results["embeddings"][i][:10])