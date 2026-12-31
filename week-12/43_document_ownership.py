import chromadb
from sentence_transformers import SentenceTransformer

client = chromadb.PersistentClient(path="./tenant_db")

collection = client.get_or_create_collection(
    name="multi_tenant_rag"
)

model = SentenceTransformer("all-MiniLM-L6-v2")

documents = [
    "Rama's father was King Dasharatha.",
    "Rama's wife was Sita.",
    "Arjuna was a great warrior.",
    "Krishna guided Arjuna in the Bhagavad Gita."
]

embeddings = model.encode(documents).tolist()

# Store documents with ownership metadata
collection.upsert(
    ids=["1", "2", "3", "4"],
    documents=documents,
    embeddings=embeddings,
    metadatas=[
        {
            "tenant_id": "company_a",
            "document_id": "101",
            "uploaded_by": "user_1",
            "source": "ramayana.pdf"
        },
        {
            "tenant_id": "company_a",
            "document_id": "101",
            "uploaded_by": "user_1",
            "source": "ramayana.pdf"
        },
        {
            "tenant_id": "company_b",
            "document_id": "102",
            "uploaded_by": "user_2",
            "source": "mahabharata.pdf"
        },
        {
            "tenant_id": "company_b",
            "document_id": "102",
            "uploaded_by": "user_2",
            "source": "mahabharata.pdf"
        }
    ]
)

tenant_id = input("Enter tenant ID: ")
question = input("Enter question: ")

query_embedding = model.encode(question).tolist()

# Retrieve only the selected tenant's documents
results = collection.query(
    query_embeddings=[query_embedding],
    where={"tenant_id": tenant_id},
    n_results=2,
    include=["documents", "metadatas"]
)

print("\n--- Search Results ---")

for doc, metadata in zip(
    results["documents"][0],
    results["metadatas"][0]
):
    print("Content:", doc)
    print("Tenant ID:", metadata["tenant_id"])
    print("Document ID:", metadata["document_id"])
    print("Uploaded by:", metadata["uploaded_by"])
    print("Source:", metadata["source"])
    print()