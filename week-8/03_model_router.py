from importlib import import_module


# ----------------------------------
# Load Models
# ----------------------------------

local_model = import_module(
    "01_local_ramayana"
)

gemini_model = import_module(
    "02_gemini_model"
)


# ----------------------------------
# Model Router
# ----------------------------------

def route_question(question, history):

    question_lower = question.lower().strip()

    question_words = (
        "who", "what", "why",
        "when", "where", "how",
        "which", "whose", "whom",
        "tell", "explain"
    )

    if question_lower.startswith(question_words):

        print("\nSelected Model: Gemini")

        answer = gemini_model.generate_answer(
            question,
            history
        )

        return answer

    else:

        print("\nSelected Model: Mini-GPT")

        answer = local_model.generate_text(
            question
        )

        return answer


# ----------------------------------
# Main Chatbot
# ----------------------------------

def main():

    history = []

    print("\nHybrid AI Assistant Started!")
    print("Type 'exit' to stop.")
    print("Type 'clear' to clear memory.\n")

    while True:

        question = input("You: ").strip()

        if question.lower() == "exit":
            print("Chatbot stopped!")
            break

        if question.lower() == "clear":
            history.clear()
            print("Conversation memory cleared!\n")
            continue

        if not question:
            continue

        answer = route_question(
            question,
            history
        )

        print("\nAssistant:", answer)

        # Store conversation
        history.append({
            "question": question,
            "answer": answer
        })

        # Keep last 5 turns
        history = history[-5:]

        print("Memory turns:", len(history))
        print()


# ----------------------------------
# Entry Point
# ----------------------------------

if __name__ == "__main__":
    main()