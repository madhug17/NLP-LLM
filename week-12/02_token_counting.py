"""
We'll implement:
- Input token counting
- Output token counting
- Total token tracking
- Retrieved context token counting
- Token usage per question
- Cumulative token usage
we use this print("Input tokens:", response.total_tokens)
usage = response.usage_metadata

print("Input tokens:", usage.prompt_token_count)
print("Output tokens:", usage.candidates_token_count)
print("Total tokens:", usage.total_token_count)
"""
from pathlib import Path
from google.genai import types
import importlib.util

# ---------------- IMPORT PREVIOUS MODULE ----------------

BASE_DIR = Path(__file__).resolve().parent
MODULE_PATH = BASE_DIR / "01_conversational_query_rewriting.py"
spec = importlib.util.spec_from_file_location(
    "conversational_rag",
    MODULE_PATH
)
rag = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rag)

# ---------------- EXISTING COMPONENTS ----------------

client_gm = rag.client_gm
MODEL_NAME = rag.MODEL_NAME
retrieval = rag.retrieval

chat_history = []
MAX_HISTORY = 5

# ---------------- TOKEN COUNTERS ----------------

total_input_tokens = 0
total_output_tokens = 0
total_tokens_used = 0


# ---------------- COUNT INPUT TOKENS ----------------

def count_tokens(text):

    response = client_gm.models.count_tokens(
        model=MODEL_NAME,
        contents=text
    )

    return response.total_tokens


# ---------------- GENERATE WITH TOKEN TRACKING ----------------

def generate_with_tracking(prompt, task):

    global total_input_tokens
    global total_output_tokens
    global total_tokens_used

    # Count tokens before sending the prompt
    input_tokens = count_tokens(prompt)

    print(f"\n--- {task} ---")
    print("Input tokens before generation:", input_tokens)

    # Generate response
    response = client_gm.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.0
        )
    )

    # Get actual token usage
    usage = response.usage_metadata

    if usage:

        actual_input = usage.prompt_token_count or 0
        output_tokens = usage.candidates_token_count or 0
        thinking_tokens = usage.thoughts_token_count or 0
        total_tokens = usage.total_token_count or 0

        # Update cumulative counters
        total_input_tokens += actual_input
        total_output_tokens += output_tokens
        total_tokens_used += total_tokens

        print("\n--- Token Usage ---")
        print("Input tokens:", actual_input)
        print("Output tokens:", output_tokens)
        print("Thinking tokens:", thinking_tokens)
        print("Total tokens:", total_tokens)

    return response.text.strip()


# ---------------- QUERY REWRITING ----------------

def rewrite_question(question):

    if not chat_history:
        return question

    prompt = f"""
    Rewrite the current question into a standalone question
    using the conversation history.

    Rules:
    - Resolve pronouns.
    - Preserve the original meaning.
    - Do not answer the question.
    - Do not invent information.
    - Return only the rewritten question.

    Conversation History:
    {chat_history}

    Current Question:
    {question}
    """

    return generate_with_tracking(
        prompt,
        "Query Rewriting"
    )


# ---------------- ANSWER GENERATION ----------------

def generate_answer(question, context):

    prompt = f"""
    Answer the question using only the provided context.

    If the context does not contain the answer,
    say that you do not have enough information.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    return generate_with_tracking(
        prompt,
        "Answer Generation"
    )


# ---------------- MAIN PROGRAM ----------------

if __name__ == "__main__":

    print("\nToken Counting RAG Started")

    while True:

        question = input("\nEnter question: ").strip()

        if question.lower() in ["exit", "stop"]:
            break

        if not question:
            continue

        try:

            # Step 1: Rewrite question
            rewritten_question = rewrite_question(question)

            print("\n--- Rewritten Question ---")
            print(rewritten_question)

            # Step 2: Retrieve documents
            results = retrieval(rewritten_question)

            documents = results["documents"][0]

            context = "\n\n".join(documents)

            # Step 3: Count context tokens
            context_tokens = count_tokens(context)

            print("\n--- Retrieved Context ---")
            print("Context tokens:", context_tokens)

            # Step 4: Generate answer
            answer = generate_answer(
                rewritten_question,
                context
            )

            print("\n--- Final Answer ---")
            print(answer)

            # Step 5: Store conversation
            chat_history.append({
                "question": question,
                "rewritten_question": rewritten_question,
                "answer": answer
            })

            if len(chat_history) > MAX_HISTORY:
                chat_history.pop(0)

            # Step 6: Cumulative token usage
            print("\n--- Cumulative Token Usage ---")
            print("Total input tokens:", total_input_tokens)
            print("Total output tokens:", total_output_tokens)
            print("Total tokens used:", total_tokens_used)

        except Exception:
            import traceback
            traceback.print_exc()