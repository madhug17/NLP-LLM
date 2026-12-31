import importlib.util
from pathlib import Path

# Load existing Week-11 agent
BASE_DIR = Path(__file__).resolve().parent

agent_path = (
    BASE_DIR.parent
    / "week-11"
    / "17_final_multi_document_agent.py"
)

spec = importlib.util.spec_from_file_location(
    "multi_document_agent", agent_path
)
agent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agent)


# Tenant document mapping
TENANT_DOCUMENTS = {
    "company_a": [
        "ramayana.pdf"
    ],
    "company_b": [
        "Bhagavad-Gita-English.pdf",
        "MahabharataOfVyasa-EnglishTranslationByKMGanguli.pdf"
    ]
}


def multi_user_rag(tenant_id, question):

    # Check tenant
    if tenant_id not in TENANT_DOCUMENTS:
        print("Invalid tenant ID.")
        return

    allowed_documents = TENANT_DOCUMENTS[tenant_id]

    print("\nAllowed documents:", allowed_documents)

    # Step 1: Classification
    category = agent.classify_question(question)

    print("Question type:", category)

    # Step 2: Document routing
    routed_documents = agent.route_documents(question)

    # Keep only documents belonging to this tenant
    filenames = [
        filename
        for filename in routed_documents
        if filename in allowed_documents
    ]

    if not filenames:
        print("No matching documents available for this tenant.")
        return

    print("Selected documents:", filenames)

    # Step 3: Query decomposition
    subquestions = agent.decompose_question(
        question, category
    )

    # Step 4: Hybrid retrieval and reranking
    all_chunks = {}
    for subquestion in subquestions:
        chunks = agent.hybrid_retrieval(
            subquestion, filenames
        )

        chunks = agent.rerank_chunks(
            subquestion, chunks
        )

        for chunk in chunks:
            all_chunks[chunk["id"]] = chunk

    final_chunks = list(all_chunks.values())

    if not final_chunks:
        print("No relevant chunks found.")
        return

    # Step 5: Generate answer
    result = agent.generate_answer(
        question, category, final_chunks
    )

    if not result.get("answerable", False):
        print("Insufficient evidence.")
        return

    answer = result.get("answer", "")

    # Step 6: Verify answer
    verification = agent.verify_answer(
        question, answer, final_chunks
    )

    if not verification.get("supported", False):
        print("Answer could not be verified.")
        return

    # Step 7: Display answer
    print("\n--- FINAL ANSWER ---")
    print(answer)

    print("\nSources:")

    for source in result.get("sources", []):

        if type(source) is int and 1 <= source <= len(final_chunks):

            metadata = final_chunks[source - 1]["metadata"]

            print(
                metadata.get("filename"),
                "| Page",
                metadata.get("page_number")
            )


# Main interface
if __name__ == "__main__":

    print("Multi-User RAG Started")

    while True:

        tenant_id = input("\nEnter tenant ID: ").strip()

        if tenant_id.lower() == "exit":
            break

        question = input("Enter question: ").strip()

        multi_user_rag(tenant_id, question)