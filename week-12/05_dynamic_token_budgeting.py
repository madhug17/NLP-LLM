"""
Question + History + Retrieved Chunks
                 ↓
           Count Tokens
                 ↓
         Calculate Budget
                 ↓
      Select Important Context
                 ↓
       Remove Excess Context
                 ↓
         Send to Gemini

context means the information we give the LLM to help it answer the current question.
For example, in our Ramayana RAG project:
User question:
Who is Rama's father?

Retrieved document chunk:
King Dasharatha was the father of Rama.

We send both to Gemini.
- Question: What the user wants to know.
- Context: The information Gemini uses to answer.
- Answer: Rama's father is King Dasharatha.

our pipe line 
       User Question
             ↓
     Retrieve Documents
             ↓
      Cross-Encoder
        Reranking
             ↓
      Dynamic Budgeter
             ↓
    Count Available Tokens
             ↓
    Reserve Answer Tokens
             ↓
  Select Relevant Document Chunks
             ↓
       Build Context
             ↓
           Gemini
             ↓
       Final Answer
"""

from pathlib import Path
import importlib.util
import re
import os
import json
from google import genai
from google.genai import types
from dotenv import load_dotenv
load_dotenv()
BASE_DIR = Path(__file__).resolve().parent

MODEL_NAME = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
)
CONTEXT_WINDOW_TOKENS = int(
    os.getenv("GEMINI_CONTEXT_WINDOW", "32768")
)
MAX_OUTPUT_TOKENS = 1024
API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("GEMINI_API_KEY is missing!")
client = genai.Client(api_key=API_KEY)
WEEK11_DIR = BASE_DIR.parent / "week-11"
spec = importlib.util.spec_from_file_location(
    "week11_reranker",
    WEEK11_DIR / "05_cross_encoder_reranking.py"
)

week11 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(week11)
reranker = week11.reranker
def extract_sentences(chunks):
    sentences = []
    for chunk in chunks:
        parts = re.split(
            r'(?<=[.!?])\s+',
            chunk["text"]
        )
        for part in parts:
            sentence = " ".join(part.split())
            if len(sentence.split())<4:
                continue
            sentences.append({
                "text": sentence,
                "metadata": chunk["metadata"]
            })
        return sentences
def rerank_sentences(question,sentences):
    if not sentences:
        return []
    pairs = [
        [question,sentence["text"]]
        for sentence in sentences
    ]
    scores = reranker.predict(
        pairs,
        show_progress_bar= False
    )
    for i,sentence in enumerate(sentences):
        sentence["rerank_score"] = float(scores[i])
    ranked = sorted(
        sentences,
        key=lambda x:x["rerank_score"],
        reverse=True
    )
    return ranked[:5]
def build_prompt(question, context):
    return f"""
You are a helpful Ramayana assistant.

Answer the user's question using only the
provided context.

If the context does not contain enough
information, say that you do not have
sufficient information.

Include source information where available.

CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""
def count_tokens(text):
    response = client.models.count_tokens(
        model=MODEL_NAME,
        contents=text
    )
    return response.total_tokens
def calculate_budget(question):
    base_prompt = build_prompt(
        question,
        ""
    )
    base_tokens = count_tokens(base_prompt)
    available_tokens = (
        CONTEXT_WINDOW_TOKENS
        - MAX_OUTPUT_TOKENS
        - base_tokens
    )
    print("\n--- TOKEN BUDGET ---")
    print("Context window:", CONTEXT_WINDOW_TOKENS)
    print("Base Prompt tokens:",base_prompt)
    print("Reserved output tokens:", MAX_OUTPUT_TOKENS)
    print("Available context tokens:", available_tokens)
    if available_tokens <= 0:
        raise ValueError(
            "Question and instructions exceed the available input budget."
        )

    return available_tokens
def format_sentence(sentence, index):
    metadata = sentence["metadata"]

    source_info = json.dumps(
        metadata,
        ensure_ascii=False,
        default=str
    )
    return (
        f"[Source {index}: {source_info}]\n"
        f"{sentence['text']}"
    )
def format_sentence(sentence, index):
    metadata = sentence["metadata"]

    source_info = json.dumps(
        metadata,
        ensure_ascii=False,
        default=str
    )

    return (
        f"[Source {index}: {source_info}]\n"
        f"{sentence['text']}"
    )
def select_context(question, ranked_sentences):
    available_budget = calculate_budget(question)
    selected_sentences = []
    context = ""
    for sentence in ranked_sentences:
        candidate = format_sentence(
            sentence,
            len(selected_sentences) + 1
        )
        if context:
            new_context = context + "\n\n" + candidate
        else:
            new_context = candidate
        candidate_prompt = build_prompt(
            question,
            new_context
        )
        candidate_tokens = count_tokens(
            candidate_prompt
        )
        context_tokens = (
            candidate_tokens
            - count_tokens(build_prompt(question, ""))
        )

        print(
            f"Candidate sentence: "
            f"{sentence['rerank_score']:.4f} | "
            f"Context tokens: {context_tokens}"
        )
        if context_tokens <= available_budget:
            selected_sentences.append(sentence)
            context = new_context
            print("Selected!")
        else:
            print("Skipped: exceeds token budget.")
    return context, selected_sentences
def generate_answer(question, context):

    prompt = build_prompt(
        question,
        context
    )

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            max_output_tokens=MAX_OUTPUT_TOKENS,
            temperature=0.2
        )
    )

    return response.text
def main():

    while True:

        question = input(
            "\nEnter question: "
        ).strip()

        if question.lower() in ("exit", "stop"):
            break

        if not question:
            continue

        try:

            # Step 1: Retrieve chunks

            chunks = week11.retrieve_chunks(question)

            print("\nRetrieved chunks:", len(chunks))

            # Step 2: Rerank chunks

            ranked_chunks = week11.rerank_chunks(
                question,
                chunks
            )

            print(
                "Reranked chunks:",
                len(ranked_chunks)
            )

            # Step 3: Extract sentences

            sentences = extract_sentences(
                ranked_chunks
            )

            print(
                "Extracted sentences:",
                len(sentences)
            )

            # Step 4: Rerank sentences

            ranked_sentences = rerank_sentences(
                question,
                sentences
            )

            print(
                "Reranked sentences:",
                len(ranked_sentences)
            )

            # Step 5: Dynamic token budgeting

            context, selected = select_context(
                question,
                ranked_sentences
            )

            print(
                "\nSelected sentences:",
                len(selected)
            )

            if not selected:

                print(
                    "\nNo relevant context fits the token budget."
                )

                continue

            # Step 6: Generate answer

            print("\nSending selected context to Gemini...")

            answer = generate_answer(
                question,
                context
            )

            print("\n--- FINAL ANSWER ---")
            print(answer)

            print("\n--- FINAL CONTEXT DETAILS ---")

            print(
                "Selected sentences:",
                len(selected)
            )

            print(
                "Context tokens:",
                count_tokens(
                    build_prompt(question, context)
                )
            )

        except Exception as e:

            print("\nError:", e)


if __name__ == "__main__":
    main()
