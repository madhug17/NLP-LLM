from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct
from sentence_transformers import SentenceTransformer

# Connect to Qdrant
client = QdrantClient(path="qdrant_db")

COLLECTION_NAME = "ramayana_chunks"

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Sample documents
documents = [
    "Rama's father was King Dasharatha.",
    "Rama's wife was Sita.",
    "Rama's younger brother was Lakshmana."
]

# Generate embeddings
embeddings = model.encode(documents)

# Prepare points
points = []

for i, (document, embedding) in enumerate(
    zip(documents, embeddings)
):
    points.append(
        PointStruct( #Creates a Qdrant record
            id=i,
            vector=embedding.tolist(),
            payload={ #Stores text and metadata
                "text": document,
                "source": "ramayana.pdf"
            }
        )
    )

# Insert into Qdrant
client.upsert( 
    collection_name=COLLECTION_NAME,
    points=points
)

print("Vectors inserted successfully!")
print("Total points:", client.count(COLLECTION_NAME).count)