from qdrant_client import QdrantClient
from qdrant_client.models import Distance,VectorParams
# Local persistent database
client = QdrantClient(path="qdrant_db")
COLLECTION_NAME = "ramayana_chunks"
if not client.collection_exists(COLLECTION_NAME):
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=384,
            distance=Distance.COSINE
        )
    )
    print("Collection created successfully!")

else:
    print("Collection already exists!")

print("Qdrant ready!")