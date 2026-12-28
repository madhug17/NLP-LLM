"""
Week 11 - Multi-Document RAG

User Question
      ↓
Comparison Detection
      ↓
Attribute-Based Query Decomposition
      ↓
ChromaDB Retrieval (Top 20 per subquestion)
      ↓
Cross-Encoder Reranking (Top 5)
      ↓
Entity-Based Evidence Grouping
      ↓
Gemini Comparison Synthesis
      ↓
Final Answer with Citations
"""
from pathlib import Path
import os
import json
import chromadb
from sentence_transformers import SentenceTransformer, CrossEncoder
from google import genai
from google.genai import types
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "chroma_db"
COLLECTION_NAME = "multi_document_chunks"
MODEL_NAME = "gemini-3.5-flash-lite"
TOP_K = 20
RERANK_TOP_K = 5
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"]
)
print("Loading embedding model...")
embedding_model = SentenceTransformer(
    EMBEDDING_MODEL,
    device="cpu"
)
print("Loading cross encoder...")

reranker = CrossEncoder(
    RERANK_MODEL,
    device="cpu"
)
print("Connecting to ChromaDB...")
chroma_client = chromadb.PersistentClient(
    path=str(DB_PATH)
)

collection = chroma_client.get_collection(
    name=COLLECTION_NAME
)

print("Total chunks:", collection.count())
def is_comparison_question(question):
    keywords = [
        "difference",
        "different",
        "compare",
        "comparison",
        "versus",
        " vs ",
        "similarities"
    ]

    question = question.lower()

    return any(
        keyword in question
        for keyword in keywords
    )
def decompose_question(question):
    prompt = f"""
    You are a query decomposition system.

    Break the comparison question into separate
    entity-specific retrieval questions.

    Identify the entities being compared.

    For each entity, retrieve information about:
    - Identity
    - Family and background
    - Major roles
    - Important deeds
    - Divine significance

    Generate one focused retrieval question per entity.

    Return ONLY a JSON array in this format:

    [
        {{
            "entity": "Entity name",
            "question": "Retrieval question"
        }}
    ]

    Original Question:
    {question}
    """

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json" #tells a Gemini/GenAI API call to return its output as raw JSON instead of plain text or Markdown-wrapped prose
        )
    )

    return json.loads(response.text)
def retrieve_chunks(question):
    print("Retrieving top 20 chunks...")
    question_embedding = embedding_model.encode(
        question
    ).tolist()
    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=TOP_K,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    chunks = []
    for i in range(len(results["documents"][0])):
        similarity = 1 - results["distances"][0][i]
        chunks.append({
            "text": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "similarity": similarity
        })
    return chunks
def rerank_chunks(question,chunks):
    print("Reranking chunks...")
    if not chunks:
        return []
    pairs = [
        [question,chunk["text"]]
        for chunk in chunks
    ]
    scores = reranker.predict(
        pairs
    )
    for i, chunk in enumerate(chunks):
        chunk["rerank_score"] = float(scores[i])
    ranked_chunks = sorted(
        chunks,
        key=lambda x: x["rerank_score"],
        reverse=True
    )
    return ranked_chunks[:RERANK_TOP_K]
def build_context(entity_evidence):
    context = ""
    for entity, chunks in entity_evidence.items():
        context += f"\n\nENTITY: {entity}\n"
        for i, chunk in enumerate(chunks, start=1):
            metadata = chunk["metadata"]
            filename = metadata["filename"]
            page = metadata["page_number"]
            context += f"""
            Evidence {i}
            Source: {filename}
            Page: {page}
            Text:
            {chunk["text"]}

            ---------------------------
            """

    return context
def generate_comparison(question,context):
    prompt = f"""
You are a document-grounded comparison assistant.

    Answer the original question using ONLY
    the provided evidence.

    Important Rules:

    1. Compare entities using independently
       retrieved evidence.

    2. The documents do not need to directly
       compare the entities.

    3. Compare the same attributes where
       evidence is available.

    4. Do not invent facts.

    5. If evidence is missing for an attribute,
       write "Not established in the retrieved context".

    6. Include source filename and page number
       for each factual claim.

    7. Present the comparison in a table
       whenever appropriate.

    8. Do not confuse facts belonging to
       different entities.

    9. Do not assume every retrieved chunk
       is relevant merely because it is grouped
       under an entity.

    10. Use only supported information.

    Retrieved Evidence:

    {context}

    Original Question:

    {question}

    Final Comparison:
"""
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )
    return response.text
def generate_normal_answer(question):
    chunks = retrieve_chunks(question)
    chunks = rerank_chunks(
        question,
        chunks
    )
    context = build_context({
        "Question Evidence": chunks
    })
    prompt = f"""
    Answer the question using only
    the provided context.

    Include source filename and page number.

    If evidence is insufficient, say so.

    Context:
    {context}

    Question:
    {question}
    """

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    return response.text
def comparison_pipeline(question):
    print("\nComparison question detected.")
    print("Decomposing question using Gemini...")
    subquestions = decompose_question(question)
    print("\n--- Subquestions ---")
    for i , item in enumerate(subquestions,start=1):
        print(
            f"{i}. {item['entity']}: "
            f"{item['question']}"
        )
    entity_evidence = {}
    for item in subquestions:
        entity = item["entity"]
        subquestion = item["question"]
        print(f"\nProcessing Entity: {entity}")
        chunks = retrieve_chunks(subquestion)
        reranked_chunks = rerank_chunks(
            subquestion,
            chunks
        )
        print("\n--- Top 5 Reranked Chunks ---")
        for i, chunk in enumerate(
            reranked_chunks,
            start=1
        ):
            print(f"\nRank: {i}")

            print(
                f"Similarity: "
                f"{chunk['similarity']:.4f}"
            )

            print(
                f"Rerank Score: "
                f"{chunk['rerank_score']:.4f}"
            )

            print("Metadata:", chunk["metadata"])

            # Display actual retrieved evidence
            print("Text:", chunk["text"])

        entity_evidence[entity] = reranked_chunks

    print("\nBuilding grouped context...")

    context = build_context(entity_evidence)

    print("Generating comparison using Gemini...")

    answer = generate_comparison(
        question,
        context
    )

    return answer
if __name__ == "__main__":

    while True:
        question = input("\nEnter question: ").strip()
        if question.lower() in ["exit", "quit","stop"]:
            print("Exiting...")
            break
        if not question:
            continue

        if is_comparison_question(question):
            answer = comparison_pipeline(question)
        else:
            answer = generate_normal_answer(question)
        print("\n--- Generated Answer ---")
        print(answer)