from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
client = QdrantClient(path="qdrant_db")
COLLECTION_NAME = "ramayana_chunks"
model = SentenceTransformer("all-MiniLM-L6-v2")
question = input("Enter question: ")
query_vector = model.encode(question).tolist()
results = client.query_points( # Performs similarity search
    collection_name=COLLECTION_NAME,
    query= query_vector,
    limit=2
).points
print("\n--- SEARCH RESULTS ---")
for result in results:
    print("Text:", result.payload["text"])
    print("Score:", result.score)
    print()