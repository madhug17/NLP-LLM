# short term memory
import os
from google import genai
client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"]
)
MODEL_NAME = "gemini-3.5-flash-lite"
chat_history = []
max_chat = 5
def add_to_memory(question,answer):
    chat_history.append({ # it will stores the previous question & answer so that we can get the answer right
        "question": question,
        "answer": answer
    })
    if len(chat_history) > max_chat:
        chat_history.pop(0)
def get_memory():
    if not chat_history:
        return "No previous conversation."
    memory = ""
    for chat in chat_history:
        memory += f"User: {chat['question']}\n"
        memory += f"Agent: {chat['answer']}\n"
    return memory
def generate_answer(question):
    memory = get_memory()
    prompt = f"""
    You are a helpful AI assistant.
    Use the conversation history when relevant
    to understand the user's current question.
    Conversation History:
    {memory}
    Current Question:
    {question}
    Answer:
    """
    response =client.models.generate_content(
        model=MODEL_NAME,
        contents = prompt
    )
    answer = response.text
    add_to_memory(question,answer)
    return answer
print("Memory Agent Started!")

while True:
    question = input("\nYou: ")
    if question.lower() == "exit":
        break
    answer = generate_answer(question)
    print("\nAgent:", answer)