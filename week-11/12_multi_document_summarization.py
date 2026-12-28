"""
Retrieve chunks from each document
      ↓
Send to Gemini
      ↓
Individual summaries
      ↓
Combine summaries
      ↓
Final summary
"""

from pathlib import Path
import importlib.util

BASE_DIR = Path(__file__).resolve().parent


# Load existing cross-document reasoning module
def load_module(name, path):

    spec = importlib.util.spec_from_file_location(
        name,
        path
    )

    module = importlib.util.module_from_spec(spec)

    spec.loader.exec_module(module)

    return module


reasoning = load_module(
    "cross_document_reasoning",
    BASE_DIR / "11_cross_document_reasoning.py"
)

# Access existing router
router = reasoning.router

# Number of chunks per document
TOP_K_PER_DOCUMENT = 5

# Update the retrieval limit
reasoning.TOP_K_PER_DOCUMENT = TOP_K_PER_DOCUMENT


# Summarize an individual document
def summarize_document(
    question,
    filename,
    evidence
):

    if not evidence:
        return f"No evidence found for {filename}."

    # Build context using existing function
    context = reasoning.build_context(evidence)

    prompt = f"""
You are a document summarization assistant.

Document: {filename}

User request:
{question}

Instructions:
1. Summarize the provided evidence.
2. Identify the main ideas and important facts.
3. Keep the summary clear and concise.
4. Use ONLY the provided evidence.
5. Do not invent information.
6. Include relevant page citations.
7. If evidence is insufficient, mention it.

Evidence:
{context}

Generate an individual document summary.
"""

    response = router.client.models.generate_content(
        model=router.MODEL_NAME,
        contents=prompt
    )

    return response.text


# Combine individual document summaries
def combine_summaries(
    question,
    summaries
):

    if not summaries:
        return "No summaries available."

    summary_parts = []

    for filename, summary in summaries.items():

        summary_parts.append(
            f"""
Document: {filename}

Summary:
{summary}
"""
        )

    combined_context = "\n".join(summary_parts)

    prompt = f"""
You are a multi-document summarization assistant.

User request:
{question}

Instructions:
1. Combine the individual document summaries.
2. Identify common themes.
3. Explain important differences.
4. Preserve relevant source citations.
5. Do not invent facts.
6. Use ONLY the provided summaries.

Individual summaries:
{combined_context}

Generate a clear combined summary.
"""

    response = router.client.models.generate_content(
        model=router.MODEL_NAME,
        contents=prompt
    )

    return response.text


# Display individual summaries
def display_individual_summaries(summaries):

    print("\n--- Individual Summaries ---")

    for filename, summary in summaries.items():

        print(f"\nDocument: {filename}")

        print(summary)


# Display evidence sources
def display_sources(evidence):

    print("\n--- Evidence Sources ---")

    for index, item in enumerate(evidence, start=1):

        metadata = item["metadata"]

        print(
            f"{index}. "
            f"{metadata.get('filename')} | "
            f"Page: {metadata.get('page_number')}"
        )


# Main execution
if __name__ == "__main__":

    while True:

        question = input("\nEnter summarization request: ")

        if question.lower() == "exit":
            break

        # Step 1: Route the question
        routing_result = router.route_question(question)

        selected_documents = routing_result["documents"]

        print("\n--- Routing Decision ---")
        print("Route:", routing_result["route"])
        print("Selected documents:", selected_documents)

        # Store individual summaries
        summaries = {}

        # Store all retrieved evidence
        all_evidence = []

        # Step 2: Process each document separately
        for filename in selected_documents:

            print(f"\nRetrieving chunks from: {filename}")

            evidence = (
                reasoning.retrieve_cross_document_evidence(
                    question,
                    [filename]
                )
            )

            all_evidence.extend(evidence)

            print("Retrieved chunks:", len(evidence))

            # Step 3: Generate individual summary
            print(f"Summarizing: {filename}")

            summary = summarize_document(
                question,
                filename,
                evidence
            )

            summaries[filename] = summary

        # Step 4: Display individual summaries
        display_individual_summaries(summaries)

        # Step 5: Generate combined summary
        print("\nCombining summaries...")

        final_summary = combine_summaries(
            question,
            summaries
        )

        # Step 6: Display final summary
        print("\n--- Final Combined Summary ---")

        print(final_summary)

        # Step 7: Display source references
        display_sources(all_evidence)