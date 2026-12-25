import json
import time
import importlib.util
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


# ==========================================
# 1. Load Existing Modules
# ==========================================

def load_module(name, filename):

    spec = importlib.util.spec_from_file_location(
        name,
        BASE_DIR / filename
    )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


# Load semantic memory

memory = load_module(
    "semantic_memory",
    "29_semantic_memory.py"
)


# Load final hybrid agent

agent = load_module(
    "hybrid_agent",
    "26_final_hybrid_agent.py"
)


# ==========================================
# 2. Synchronize Long-Term Memory
# ==========================================

memory.sync_memories()


# ==========================================
# 3. Final Memory Agent
# ==========================================

def final_memory_agent(question):

    start_time = time.perf_counter()

    print("\n========== Memory Agent ==========")

    # Rewrite follow-up questions using
    # current conversation history

    rewritten_question = agent.rewrite_question(
        question
    )

    # Search long-term semantic memory

    result = memory.search_memory(
        rewritten_question,
        threshold=0.95
    )

    # ======================================
    # Cache Hit
    # ======================================

    if result:

        print("\n[Semantic Cache Hit]")

        answer = result["answer"]

        route = result["route"]

        model_used = "semantic_memory"

        print("Previous Question:", result["question"])

        print("Similarity:", result["similarity"])

    # ======================================
    # Cache Miss
    # ======================================

    else:

        print("\n[Semantic Cache Miss]")

        print("Sending to hybrid agent...")

        result = agent.final_agent(
            rewritten_question
        )

        answer = result["answer"]

        route = result["selected_route"]

        model_used = result["model_used"]

        # Save valid routed responses

        if route in ("retrieval", "calculator", "general"):

            memory.save_semantic_memory(
                rewritten_question,
                answer,
                route
            )

    # Update short-term conversation memory

    if model_used == "semantic_memory":

        agent.save_memory(
            rewritten_question,
            answer
        )

    return {
        "question": question,
        "rewritten_question": rewritten_question,
        "selected_route": route,
        "model_used": model_used,
        "answer": answer,
        "execution_time": round(
            time.perf_counter() - start_time,
            2
        )
    }


# ==========================================
# 4. Main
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

        try:

            result = final_memory_agent(question)

            print("\n========== Final Result ==========")

            print(json.dumps(
                result,
                indent=4,
                ensure_ascii=False
            ))

        except Exception as e:

            print("Agent Error:", e)