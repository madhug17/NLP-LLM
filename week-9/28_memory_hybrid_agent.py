import json
import time
from pathlib import Path
import importlib.util
import sys

BASE_DIR = Path(__file__).resolve().parent


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


router = load_module(
    "router",
    BASE_DIR / "23_router_agent.py"
)

WEEK8_DIR = BASE_DIR.parent / "week-8"

sys.path.insert(0, str(WEEK8_DIR))
local = load_module(
    "local",
    WEEK8_DIR / "01_local_ramayana.py"
)

memory_db = load_module(
    "memory_db",
    BASE_DIR / "27_long_term_memory.py"
)


MAX_HISTORY = 5

chat_memory = []


def load_persistent_memory():

    global chat_memory

    memory_db.initialize_memory()

    memories = memory_db.get_memories(MAX_HISTORY)

    chat_memory = [
        {
            "question": question,
            "answer": answer
        }
        for question, answer, route, timestamp
        in reversed(memories)
    ]

    print(f"\nLoaded {len(chat_memory)} memories.")


def save_memory(question, answer, route):

    memory_db.save_memory(
        question,
        str(answer),
        route
    )

    chat_memory.append({
        "question": question,
        "answer": str(answer)
    })

    if len(chat_memory) > MAX_HISTORY:
        chat_memory.pop(0)

    print("\n[Memory Saved to SQLite]")


def get_memory():

    if not chat_memory:
        return "No previous conversation."

    return "\n".join(
        f"User: {item['question']}\n"
        f"Assistant: {item['answer']}"
        for item in chat_memory
    )


def rewrite_question(question):

    print("\n[Memory Agent]")

    history = get_memory()

    if not chat_memory:
        return question

    prompt = f"""
    Rewrite the current question as a standalone
    question using the conversation history.

    Rules:
    - Resolve pronouns like he, she, his, her, they.
    - Preserve the original meaning.
    - Do not answer the question.
    - Do not invent missing information.
    - Return ONLY the rewritten question.

    Conversation History:
    {history}

    Current Question:
    {question}

    Standalone Question:
    """

    rewritten = router.ask_gemini(prompt).strip()

    print("Original Question:", question)
    print("Rewritten Question:", rewritten)

    return rewritten if rewritten else question


def local_agent(question, context):

    print("\n[Local Mini-GPT Agent]")

    prompt = f"""
    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    answer = local.generate_text(
        prompt,
        max_new_tokens=30
    )

    return answer


def verification_agent(question, context, answer):

    print("\n[Verification Agent]")

    prompt = f"""
    Verify the candidate answer against
    the provided Ramayana context.

    Reject the answer if it:
    - Does not answer the question.
    - Contains unsupported facts.
    - Is incomplete or irrelevant.
    - Repeats the prompt instead of answering.

    Return ONLY valid JSON:

    {{
        "approved": false,
        "reason": "Explanation"
    }}

    Question:
    {question}

    Context:
    {context}

    Candidate Answer:
    {answer}
    """

    response = router.ask_gemini(prompt).strip()

    if response.startswith("```"):
        response = response.split("\n", 1)[1]
        response = response.rsplit("```", 1)[0]

    try:
        result = json.loads(response)
        return result.get("approved") is True

    except (ValueError, AttributeError):
        return False


def hybrid_rag_agent(question):

    print("\n[Hybrid RAG Agent]")

    context = router.research_agent(question)

    local_answer = local_agent(
        question,
        context
    )

    print("\nLocal Answer:")
    print(local_answer)

    approved = verification_agent(
        question,
        context,
        local_answer
    )

    if approved:

        print("\nLocal answer approved.")

        return local_answer, "local"

    else:

        print("\nLocal answer rejected.")
        print("Switching to Gemini.")

        answer = router.answer_agent(
            question,
            context
        )

        return answer, "gemini_fallback"


def final_agent(question):

    start_time = time.perf_counter()

    print("\n========== Final Hybrid Agent ==========")

    rewritten_question = rewrite_question(question)

    decision = router.router_agent(
        rewritten_question
    )

    route = decision["route"]

    if route == "retrieval":

        answer, model_used = hybrid_rag_agent(
            rewritten_question
        )

    elif route == "calculator":

        answer = router.calculator_agent(
            rewritten_question
        )

        model_used = "python_calculator"

    elif route == "general":

        answer = router.general_agent(
            rewritten_question
        )

        model_used = "gemini"

    else:

        answer = "Invalid route."
        model_used = "none"

    if model_used != "none":

        save_memory(
            rewritten_question,
            answer,
            route
        )

    return {
        "question": question,
        "rewritten_question": rewritten_question,
        "selected_route": route,
        "model_used": model_used,
        "answer": answer,
        "execution_time": round(
            time.perf_counter() - start_time, 2
        )
    }


if __name__ == "__main__":

    load_persistent_memory()

    while True:

        question = input(
            "\nEnter your question: "
        ).strip()

        if question.lower() == "exit":
            break

        if question.lower() == "history":

            memory_db.display_memories()
            continue

        if not question:
            continue

        try:

            result = final_agent(question)

            print("\n========== Final Result ==========")

            print(json.dumps(
                result,
                indent=4,
                ensure_ascii=False
            ))

        except Exception as e:

            print("Agent Error:", e)
