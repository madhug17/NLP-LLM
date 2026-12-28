from pathlib import Path
import importlib.util
import re

from rank_bm25 import BM25Okapi

# Get current directory
BASE_DIR = Path(__file__).resolve().parent

TOP_K = 20
RRF_K = 60


# Load existing document router
def load_module(name, path):
    spec = importlib.util.spec_from_file_location(
        name,
        path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


router = load_module(
    "document_router",
    BASE_DIR / "09_document_router.py"
)


# Tokenize text for BM25
def tokenize(text):

    return re.findall(r"\w+", text.lower())


# Retrieve keyword-based results using BM25
def bm25_retrieval(question, selected_documents):

    # Apply metadata filtering
    metadata_filter = {
        "filename": {
            "$in": selected_documents
        }
    }

    # Fetch chunks from selected documents
    data = router.collection.get(
        where=metadata_filter,
        include=["documents", "metadatas"]
    )

    chunk_ids = data["ids"]
    documents = data["documents"]
    metadatas = data["metadatas"]

    if not documents:
        return []

    # Convert documents into tokens
    tokenized_corpus = [
        tokenize(document)
        for document in documents
    ]

    # Build BM25 index
    bm25 = BM25Okapi(tokenized_corpus)

    # Tokenize user question
    query_tokens = tokenize(question)

    # Calculate BM25 scores
    scores = bm25.get_scores(query_tokens)

    # Sort chunk indices by descending score
    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )

    results = []

    # Select top BM25 results
    for i in ranked_indices[:TOP_K]:

        results.append({
            "id": chunk_ids[i],
            "document": documents[i],
            "metadata": metadatas[i],
            "score": float(scores[i])
        })

    return results


# Retrieve semantic results using vector search
def vector_retrieval(question, selected_documents):

    query_embedding = router.generate_embedding(
        question
    )

    # Apply metadata filtering
    metadata_filter = {
        "filename": {
            "$in": selected_documents
        }
    }

    # Search existing ChromaDB
    results = router.collection.query(
        query_embeddings=[query_embedding],
        n_results=TOP_K,
        where=metadata_filter,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    vector_results = []

    for chunk_id, document, metadata, distance in zip(
        results["ids"][0],
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):

        vector_results.append({
            "id": chunk_id,
            "document": document,
            "metadata": metadata,
            "score": 1 - distance
        })

    return vector_results


# Reciprocal Rank Fusion
def reciprocal_rank_fusion(
    bm25_results,
    vector_results
):

    fused_scores = {}
    chunk_data = {}

    # Combine both ranked result lists
    for results in [bm25_results, vector_results]:

        for rank, item in enumerate(results, start=1):

            chunk_id = item["id"]

            # Calculate RRF score
            rrf_score = 1 / (RRF_K + rank)

            if chunk_id not in fused_scores:
                fused_scores[chunk_id] = 0

            fused_scores[chunk_id] += rrf_score

            chunk_data[chunk_id] = item

    # Sort by combined RRF score
    ranked_ids = sorted(
        fused_scores,
        key=fused_scores.get,
        reverse=True
    )

    final_results = []

    # Return top fused chunks
    for chunk_id in ranked_ids[:TOP_K]:

        item = chunk_data[chunk_id].copy()

        item["rrf_score"] = fused_scores[chunk_id]

        final_results.append(item)

    return final_results


# Display final hybrid retrieval results
def display_results(results):

    print("\n--- Hybrid Retrieval Results ---")

    for rank, item in enumerate(results, start=1):

        metadata = item["metadata"]

        print(f"\nRank: {rank}")

        print(
            f"RRF Score: {item['rrf_score']:.6f}"
        )

        print("Filename:", metadata.get("filename"))

        print("Page:", metadata.get("page_number"))

        print("Chunk:", metadata.get("chunk_index"))

        print("Text:", item["document"][:300])


# Main execution
if __name__ == "__main__":

    while True:

        question = input("\nEnter question: ")

        if question.lower() == "exit":
            break

        # Step 1: Route question
        routing_result = router.route_question(
            question
        )

        selected_documents = routing_result["documents"]

        print("\n--- Routing Decision ---")

        print("Route:", routing_result["route"])

        print("Selected documents:", selected_documents)

        # Step 2: BM25 retrieval
        print("\nRunning BM25 retrieval...")

        bm25_results = bm25_retrieval(
            question,
            selected_documents
        )

        print("BM25 results:", len(bm25_results))

        # Step 3: Vector retrieval
        print("\nRunning vector retrieval...")

        vector_results = vector_retrieval(
            question,
            selected_documents
        )

        print("Vector results:", len(vector_results))

        # Step 4: Combine rankings using RRF
        print("\nApplying RRF...")

        final_results = reciprocal_rank_fusion(
            bm25_results,
            vector_results
        )

        # Step 5: Display final results
        display_results(final_results)