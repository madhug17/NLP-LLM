import time
import os
from google import genai
from google.genai import types,errors

client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"]
)
MODEL_NAME = "gemini-3.5-flash-lite"
chat = client.chats.create(model=MODEL_NAME)
def retry_api(question,MAX_ATTEMPT=3):
    delay = 2
    for attempt in range(1,MAX_ATTEMPT+1):
        try:
            print(f"\nAttempt {attempt}/{MAX_ATTEMPT}")
            response = chat.send_message(question)
            return response
        except errors.APIError as e:
            print("API Error:", e.code)
            if e.code not in(429, 500, 503, 504):
                raise
            if attempt == MAX_ATTEMPT:
                print("All attempts failed.")
                raise
            print(f"Retrying in {delay} seconds...")
            time.sleep(delay)
            delay *= 2
while True:
    question = input("\nYou: ")
    if question.lower() == 'exit':
        break
    start_time = time.perf_counter()
    try:
        print(f"\nAgent Model: {MODEL_NAME}")
        response = retry_api(question)
        print("\nGemini:", response.text)
    except errors.APIError as e:
        print("Request failed:", e)

    finally:
        elapsed = time.perf_counter() - start_time

        print(f"\nExecution Time: {elapsed:.2f}s")