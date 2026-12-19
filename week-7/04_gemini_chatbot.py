from google import genai
from google.genai import types
import os
API_KEY = os.environ.get("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("Gemini API key not found!")
client = genai.Client(
    api_key=API_KEY,
    http_options=types.HttpOptions(timeout=120000)
)
chat = client.chats.create(
    model="gemini-3.8-flash"
)#Maintains one conversation
print("Gemini Chatbot Started!")
print("Type 'exit' to stop.\n")
while True:
    prompt = input("you:")
    if prompt.lower() == "exit":
        print("Chatbot closed!")
        break
    try:
        response = chat.send_message(prompt) # about send_message : Sends a new message with previous chat history
        print("\nGemini:", response.text)
        print()
    except Exception as e:
        print("\nError:", type(e).__name__, str(e))
# the chat it stored in RAM locally and in 11th line it will store the history 
