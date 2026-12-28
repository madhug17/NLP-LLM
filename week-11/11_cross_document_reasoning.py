"""
How is the concept of duty in the Ramayana connected to the teachings of Krishna in the Bhagavad Gita?

Our system should:
1. Identify the relevant documents.
2. Retrieve evidence separately from each document.
3. Connect the evidence.
4. Generate a combined answer.
5. Cite the source documents and pages.

User Question
      ↓
Document Router
      ↓
Hybrid Retrieval (BM25 + Vector)
      ↓
Top 5 chunks per document
      ↓
Combine all chunks
      ↓
Send question + evidence to Gemini
      ↓
Cross-document reasoning
      ↓
Final Answer + Sources

"""
from pathlib import Path
import importlib.util
BASE_DIR = Path(__file__).resolve().parent
def load_module(name,path):
    spec = importlib.util.spec_from_file_location(
        name,path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
hybrid = load_module(
    "hybrid_retrieval",
    BASE_DIR / "10_multi_document_hybrid_retrieval.py"
)
router = hybrid.router
TOP_K_PER_DOCUMENT = 5
def retrieve_cross_document_evidence(
        question,
        selected_question
):
    all_evidence = []
    for filename in selected_question:
        print(f"\nRetrieving from: {filename}")
        # Search only within the current document
        bm25_results = hybrid.bm25_retrieval(
            question,
            [filename]
        )
        vector_results = hybrid.vector_retrieval(
            question,
            [filename]
        )
        # Combine BM25 and vector rankings
        fused_results =hybrid.reciprocal_rank_fusion(
            bm25_results,
            vector_results
        )
        top_results = fused_results[:TOP_K_PER_DOCUMENT]
        for item in top_results:
            all_evidence.append(item)
    return all_evidence
def build_context(evidence):
    context_parts = []
    for index, item in enumerate(evidence,start=1):
        metadata = item["metadata"]
        filename = metadata.get("filename", "Unknown")
        page = metadata.get("page_number", "Unknown")
        chunk_index = metadata.get("chunk_index", "Unknown")
        context_parts.append(
            f"""
Evidence {index}
Document: {filename}
Page: {page}
Chunk: {chunk_index}

Text:
{item["document"]}
"""
        )
        return "\n".join(context_parts)
def cross_document_reasoning(question,evidence):
    if not evidence:
        return "No relevant evidence was retrieved."
    context = build_context(evidence)
    prompt = f"""
You are a cross-document reasoning assistant.

Answer the question using ONLY the provided evidence.

Instructions:
1. Identify relevant facts from each document.
2. Connect related facts across documents.
3. Explain similarities and differences when relevant.
4. Do not invent facts or relationships.
5. Distinguish direct evidence from inference.
6. Cite the filename and page number for each factual claim.
7. If evidence is insufficient, clearly say so.

Question:
{question}

Evidence:
{context}

Provide a clear, evidence-based answer.
"""
    response = router.client.models.generate_content(
        model=router.MODEL_NAME,
        contents=prompt
    )
    return  response.text
def display_sources(evidence):
    print("\n--- Evidence Sources ---")

    for index, item in enumerate(evidence, start=1):

        metadata = item["metadata"]

        print(
            f"{index}. "
            f"{metadata.get('filename')} | "
            f"Page: {metadata.get('page_number')}"
        )
if __name__ == "__main__":
    while True:
        question = input("\nEnter question: ")
        if question.lower() == "exit":
            break
         # Step 1: Route the question
        routing_result = router.route_question(question)
        selected_documents = routing_result["documents"]
        print("\n--- Routing Decision ---")
        print("Route:", routing_result["route"])
        print("Selected documents:", selected_documents)
        # Step 2: Retrieve evidence from each document
        evidence = retrieve_cross_document_evidence(
            question,
            selected_documents
        )

        print("\nTotal evidence chunks:", len(evidence))

        # Step 3: Perform cross-document reasoning
        print("\nPerforming cross-document reasoning...")

        answer = cross_document_reasoning(
            question,
            evidence
        )

        # Step 4: Display final answer
        print("\n--- Final Answer ---")

        print(answer)

        # Step 5: Display source references
        display_sources(evidence)