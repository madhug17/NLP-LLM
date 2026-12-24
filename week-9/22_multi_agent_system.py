import os
import json
import time
from sentence_transformers import SentenceTransformer
import chromadb
from pathlib import Path
from google import genai
MODEL_NAME = "gemini-3.5-flash-lite"
TOP_K = 5
MAX_REVISIONS = 2
BASE_DIR = Path(__file__).resolve().parent
DB_PATH  = BASE_DIR.parent/ "week-5" / "chroma_db"
API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("GEMINI_API_KEY is missing")
client = genai.Client(api_key=API_KEY)
embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)
chroma_client = chromadb.PersistentClient(
    path=str(DB_PATH)
)
collection = chroma_client.get_collection(
    name="ramayana_chunks"
)
def ask_gemini(prompt):
    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt
            )
            return response.text
        except Exception as e:
            if attempt == 2:
                raise
            wait_time = 2 ** attempt
            print(f"API error: {e}")
            print(f"Retrying in {wait_time}s")
            time.sleep(wait_time)
def research_agent(question):
    print("\n[Research Agent]")
    embedding = embedding_model.encode(
        question
    ).tolist()
    results = collection.query(
        query_embeddings=[embedding],
        n_results=TOP_K
    )
    documents = results["documents"][0]
    print("Documents retrieved:", len(documents))
    return "\n\n".join(documents)
def answer_agent(question, context):
    print("\n[Answer Agent]")
    prompt = f"""
    You are a Ramayana question-answering agent.

    Answer every part of the question using
    only the provided context.

    Do not invent facts.

    If information is missing, clearly state
    which part cannot be answered.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """
    return ask_gemini(prompt)
def critic_agent(question, context, answer):
    print("\n[Critic Agent]")
    prompt = f"""
    You are a strict answer verification agent.

    Review the answer against the provided context.

    Check for:
    1. Unsupported claims.
    2. Incorrect information.
    3. Missing facts available in the context.
    4. Confusion between people or relationships.

    If information is absent from the context,
    that alone is not a fixable issue.

    Return ONLY valid JSON in this format:

    {{
        "needs_revision": false,
        "feedback": "No fixable issues."
    }}

    If there are fixable issues, set
    needs_revision to true and explain them.

    Question:
    {question}

    Context:
    {context}

    Answer:
    {answer}
    """

    response = ask_gemini(prompt).strip()

    if response.startswith("```"):
        response = response.split("\n", 1)[1]
        response = response.rsplit("```", 1)[0]

    return json.loads(response)
def revision_agent(question, context, answer, feedback):

    print("\n[Revision Agent]")

    prompt = f"""
    You are an answer correction agent.

    Improve the answer using the critic's feedback.

    Use only the provided context.
    Preserve correct information.
    Remove unsupported claims.
    Do not invent missing information.

    Question:
    {question}

    Context:
    {context}

    Previous Answer:
    {answer}

    Critic Feedback:
    {feedback}

    Revised Answer:
    """
    return ask_gemini(prompt)
def coordinator_agent(question):
    start_time = time.perf_counter()
    print("\n========== Multi-Agent System ==========")
    # Step 1: Research
    context = research_agent(question)
    # Step 2: Generate answer
    answer = answer_agent(question, context)

    print("\nInitial Answer:\n", answer)

    revisions = 0
    approved = False

    # Step 3: Critique and revise

    for attempt in range(MAX_REVISIONS + 1):

        print(f"\nReview Round: {attempt + 1}")

        review = critic_agent(
            question,
            context,
            answer
        )

        print("Critic Feedback:", review)

        # Stop if answer is approved

        if review["needs_revision"] is False:

            approved = True
            print("\nAnswer approved by critic.")

            break

        # Stop if revision limit is reached

        if revisions >= MAX_REVISIONS:
            print("\nMaximum revisions reached.")
            break

        # Send feedback to revision agent

        answer = revision_agent(
            question,
            context,
            answer,
            review["feedback"]
        )

        revisions += 1

        print(f"\nRevision {revisions}:\n{answer}")

    return {
        "question": question,
        "answer": answer,
        "revisions": revisions,
        "approved": approved,
        "execution_time": round(
            time.perf_counter() - start_time, 2
        )
    }


# ==========================================
# 9. Main
# ==========================================

if __name__ == "__main__":

    while True:

        question = input(
            "\nEnter your question: "
        ).strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        result = coordinator_agent(question)

        print("\nFinal Result:")

        print(
            json.dumps(
                result,
                indent=4,
                ensure_ascii=False
            )
        )