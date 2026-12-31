import chromadb
from sentence_transformers import SentenceTransformer
client = chromadb.PersistentClient(
    path="./tenant_db"
)
collection = client.get_or_create_collection(
    name="multi_tenant_rag"
)
model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)
documents = [
    "Rama's father was King Dasharatha.",
    "Rama's wife was Sita.",
    "Arjuna was a great warrior.",
    "Krishna guided Arjuna in the Bhagavad Gita."
]
embedding = model.encode(documents).tolist()
collection.upsert(
    ids=["1", "2", "3", "4"],
    documents = documents,
    embeddings = embedding,
    metadatas=[
        {"tenant_id": "company_a"},
        {"tenant_id": "company_a"},
        {"tenant_id": "company_b"},
        {"tenant_id": "company_b"}
    ]
)
tenant_id = input("Enter tenant ID: ")
question = input("Enter question: ")
query_embedding = model.encode(question).tolist()

results = collection.query(
    query_embeddings=[query_embedding],
    where={"tenant_id": tenant_id},
    n_results=2
)
print("\n--- Search Results ---")
for doc in results["documents"][0]:
    print(doc)