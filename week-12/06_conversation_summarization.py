"""
New conversation message
          ↓
Count history tokens
          ↓
More than 500 tokens?
    ├── No  → Keep chatting
    └── Yes → Ask Gemini to summarize older messages
"""
"""
Automatic Conversation Summarization

1. Store conversation history
2. Count history tokens
3. Check summarization threshold
4. Summarize older messages using Gemini
5. Preserve recent messages
6. Update the conversation summary
"""
import os
from dotenv import load_dotenv
from google import genai
load_dotenv()

API_KEY  = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("GEMINI_API_KEY is missing!")
client = genai.Client(
    api_key=API_KEY
)
MODEL_NAME = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
)
TOKEN_THRESHOLD = 500
RECENT_MESSAGES = 5
chat_history = []
conversation_summary = ""
def count_tokens(text):
    if not text.strip():
        return 0
    response = client.models.count_tokens(
        model=MODEL_NAME,
        contents=text
    )
    return response.total_tokens
def format_history(history):
    return "\n".join(
        f"{message["role"]}: {message["content"]}"
        for message in history
    )
def generate_summary(old_messages,previous_summary):
    prompt = f"""
Summarize the following conversation.

Preserve:
- Important names and facts
- User preferences
- Previous decisions
- Unresolved questions

Do not invent information.

Previous summary:
{previous_summary}

Older conversation:
{format_history(old_messages)}

Updated summary:
"""
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents = prompt
    )
    return response.text
def manage_history():
    global chat_history
    global conversation_summary
    history_text = format_history(chat_history)
    history_tokens = count_tokens(history_text)
    print("\nHistory tokens:", history_tokens)
    print("Threshold:", TOKEN_THRESHOLD)
    if history_tokens <= TOKEN_THRESHOLD:
        print("Summarization not required.")
        return
    if len(chat_history) <= RECENT_MESSAGES:
        print("Not enough older messages to summarize.")
        return
    print("\nSummarization triggered!")
    old_messages = chat_history[:-RECENT_MESSAGES]
    recent_messages = chat_history[-RECENT_MESSAGES:]
    new_summary = generate_summary(
        old_messages,
        conversation_summary
    )
    if not new_summary or not new_summary.strip():
        raise ValueError("Gemini returned an empty summary.")
    conversation_summary = new_summary
    chat_history = recent_messages
    print("\n--- CONVERSATION SUMMARY ---")
    print(conversation_summary)
    print("\nRecent messages:", len(chat_history))
def generate_answer(question):

    prompt = f"""
You are a helpful Ramayana assistant.

Previous conversation summary:
{conversation_summary}

Recent conversation:
{format_history(chat_history)}

Current question:
{question}

Answer:
"""

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    return response.text
def main():

    print("Conversation Summarization Started")

    while True:

        question = input("\nEnter question: ").strip()

        if question.lower() in ("exit", "stop"):
            break

        if not question:
            continue
        try:
            answer = generate_answer(question)
            print("\n--- ANSWER ---")
            print(answer)
            chat_history.append({
                "role": "User",
                "content": question
            })
            chat_history.append({
                "role": "Assistant",
                "content": answer
            })
            manage_history()
        except Exception as e:
            print("\nError:", e)
if __name__ == "__main__":
    main()
