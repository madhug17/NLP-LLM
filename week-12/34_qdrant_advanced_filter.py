from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

client = QdrantClient(path="qdrant_db")
model = SentenceTransformer("all-MiniLM-L6-v2")

COLLECTION_NAME = "filter_demo"

# Create collection
if not client.collection_exists(COLLECTION_NAME):
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=384,
            distance=models.Distance.COSINE
        )
    )

# Sample documents with metadata
documents = [
    {
        "text": "Rama's father was King Dasharatha.",
        "source": "ramayana.pdf",
        "page": 10
    },
    {
        "text": "Rama's wife was Sita.",
        "source": "ramayana.pdf",
        "page": 25
    },
    {
        "text": "Rama's younger brother was Lakshmana.",
        "source": "ramayana.pdf",
        "page": 45
    },
    {
        "text": "Krishna's father was Vasudeva.",
        "source": "mahabharata.pdf",
        "page": 15
    }
]

# Generate and insert embeddings
embeddings = model.encode([doc["text"] for doc in documents])

points = [
    models.PointStruct(
        id=i,
        vector=embedding.tolist(),
        payload=doc
    )
    for i, (doc, embedding) in enumerate(
        zip(documents, embeddings)
    )
]

client.upsert(
    collection_name=COLLECTION_NAME,
    points=points
)

# User question
question = input("Enter question: ")
query_vector = model.encode(question).tolist()

# Advanced metadata filtering
results = client.query_points(
    collection_name=COLLECTION_NAME,
    query=query_vector,
    query_filter=models.Filter(
        must=[
            models.FieldCondition(
                key="source",
                match=models.MatchValue(value="ramayana.pdf")
            ),
            models.FieldCondition(
                key="page",
                range=models.Range(gte=10, lte=30)
            )
        ]
    ),
    limit=3
).points

print("\n--- FILTERED RESULTS ---")

for result in results:
    print("Text:", result.payload["text"])
    print("Page:", result.payload["page"])
    print("Score:", result.score)
    print()