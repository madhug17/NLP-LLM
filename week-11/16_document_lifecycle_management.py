"""Existing ChromaDB
       ↓
New PDF
       ↓
Extract text
       ↓
Chunking
       ↓
Generate embeddings
       ↓
Add new chunks to ChromaDB

Why do we need this?
Imagine our ChromaDB contains:
- Ramayana
- Mahabharata
- Bhagavad Gita
Tomorrow, we want to add another PDF without rebuilding the entire database.

Operation	What we'll do
Create	Insert a new PDF's chunks and embeddings
Read	Check existing documents and chunk counts
Update	Replace an existing document's chunks
Delete	Remove a document and all its chunks

1. Create - Insert document chunks
2. Read - Display stored documents
3. Update - Modify existing chunks
4. Delete - Remove document chunks
5. Prevent duplicate indexing
6. Display database statistics

"""
import chromadb
from pathlib import Path
from sentence_transformers import SentenceTransformer
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "chroma_db"
# Separate collection for testing
COLLECTION_NAME = "lifecycle_test_chunks"
print("Loading embedding model...")

model = SentenceTransformer(
    "all-MiniLM-L6-v2",
    device="cpu"
)
client = chromadb.PersistentClient(
    path=str(DB_PATH)
)
collection = client.get_or_create_collection(
    name=COLLECTION_NAME
)
print("Test collection ready.")
def insert_document(document_id,filename,chunks):
    existing = collection.get(
        where={"document_id":document_id}
    )
    if existing["ids"]:
        print("Document already exists!")
        return
    ids = []
    documents = []
    metadatas = []
    for i,chunk in enumerate(chunks):
        chunk_id = f"{document_id}_{i}"
        ids.append(chunk_id)
        documents.append(chunk)
        metadatas.append({
            "document_id": document_id,
            "filename": filename,
            "chunk_index": i
        })
        embeddings = model.encode(
            documents
        ).tolist()
        collection.add( #inserting into collection
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas
        )
        print(f"Inserted {len(ids)} chunks successfully.")
def read_documents():
    results = collection.get( # taking the information from the collection 
        include=["documents", "metadatas"]
    )
    if not results["ids"]:
        print("Collection is empty.")
        return
    for chunk_id,document,metadata in zip(
        results["ids"],
        results["documents"],
        results["metadatas"]
    ):
        print("\nChunk ID:", chunk_id)
        print("Document:", document)
        print("Metadata:", metadata)
def update_chunk(chunk_id,new_text):
    existing = collection.get(
        ids=[chunk_id]
    )
    if not existing["ids"]:
        print("Chunk not found.")
        return
    # Generate new embedding
    embedding = model.encode(
        new_text
    ).tolist()
    collection.update(
        ids=[chunk_id],
        documents=[new_text],
        embeddings=[embedding]
    )
    print("Chunk updated successfully.")
"""
def delete_document(document_id):

    existing = collection.get(
        where={"document_id": document_id}
    )

    if not existing["ids"]:
        print("Document not found.")
        return

    collection.delete(
        where={"document_id": document_id}
    )

    print(
        f"Deleted {len(existing['ids'])} chunks."
    )

"""
def database_info():
    results = collection.get(
        include=["metadatas"]
    )
    document_ids = set()

    for metadata in results["metadatas"]:

        document_ids.add(
            metadata["document_id"]
        )

    print("\n--- Database Information ---")

    print("Collection:", COLLECTION_NAME)

    print("Total chunks:", collection.count())

    print("Total documents:", len(document_ids))

    print("Document IDs:", document_ids)
def main():

    while True:

        print("\n" + "=" * 45)
        print("DOCUMENT LIFECYCLE MANAGEMENT")
        print("=" * 45)

        print("1. Insert document")
        print("2. Read documents")
        print("3. Update chunk")
        print("4. Delete document")
        print("5. Database statistics")
        print("6. Exit")

        choice = input("\nEnter choice: ")

        # CREATE
        if choice == "1":

            document_id = input("Document ID: ")

            filename = input("Filename: ")

            chunks = [
                "Rama was the prince of Ayodhya.",
                "Rama's father was King Dasharatha.",
                "Sita was Rama's wife."
            ]

            insert_document(
                document_id,
                filename,
                chunks
            )

        # READ
        elif choice == "2":

            read_documents()

        # UPDATE
        elif choice == "3":

            chunk_id = input("Chunk ID: ")

            new_text = input("New text: ")

            update_chunk(
                chunk_id,
                new_text
            )

        # DELETE
        #elif choice == "4":
#
 #           document_id = input("Document ID: ")
#
 #           confirm = input("Confirm deletion (yes/no): ")
#
 #           if confirm.lower() == "yes":
  #              delete_document(document_id)
   #         else:
    #           print("Deletion cancelled.")

        # STATISTICS
        elif choice == "5":

            database_info()

        # EXIT
        elif choice == "6":

            print("Exiting...")
            break

        else:

            print("Invalid choice.")


# -----------------------------------
# Run Program
# -----------------------------------

if __name__ == "__main__":

    main()