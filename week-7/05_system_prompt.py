
from google import genai
from google.genai import types
import os
import time

# ==================================
# 1. API KEY
# ==================================

API_KEY = os.environ.get("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("Gemini API key not found!")

# ==================================
# 2. CREATE GEMINI CLIENT
# ==================================

client = genai.Client(
    api_key=API_KEY,
    http_options=types.HttpOptions(
        timeout=120000
    )
)

# ==================================
# 3. SYSTEM PROMPT
# ==================================

system_prompt = """
You are an expert AI and Machine Learning teacher.

Rules:
1. Explain concepts in simple language.
2. Give practical examples.
3. Use tables when comparing concepts.
4. Keep answers concise but informative.
5. Explain technical terms clearly.
"""

# ==================================
# 4. CREATE CHAT SESSION
# ==================================

chat = client.chats.create(
    model="gemini-3.8-flash",
    config=types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=0.7,
        max_output_tokens=1024,
        thinking_config=types.ThinkingConfig(
            thinking_budget=0
        )
    )
)

print("AI Teacher Chatbot Started!")
print("Type 'exit' to stop.\n")

# ==================================
# 5. CHAT LOOP
# ==================================

while True:

    prompt = input("You: ").strip()

    if prompt.lower() == "exit":
        print("Chatbot closed!")
        break

    if not prompt:
        print("Please enter a message.\n")
        continue

    try:
        print("\nSending request to Gemini...")

        start_time = time.time()

        response = chat.send_message(prompt)

        elapsed = time.time() - start_time

        print(f"\nResponse received in {elapsed:.2f} seconds")

        # ==================================
        # 6. DISPLAY RESPONSE
        # ==================================

        print("\nRaw response:")
        print(response)

        print("\nGenerated text:")

        if response.text:
            print(response.text)
        else:
            print("No text was returned.")

            print("\nCandidates:")
            print(response.candidates)

    except Exception as e:

        print("\nAPI ERROR:")
        print("Error type:", type(e).__name__)
        print("Error details:", str(e))

        print("\nPlease try again after a short delay.")
        time.sleep(3)

    print("\n" + "-" * 50 + "\n")
