
from google import genai
from google.genai import types
import os
import time

API_KEY = os.environ.get("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("Gemini API key not found!")

# Allow up to 120 seconds for the request
client = genai.Client(
    api_key=API_KEY,
    http_options=types.HttpOptions(timeout=120000)
)

prompt = input("Enter your prompt: ")

try:
    print("\nSending request to Gemini...")
    start = time.time()

    response = client.models.generate_content(
        model="gemini-3.8-flash",
        contents=prompt
    )

    print(f"\nResponse received in {time.time() - start:.2f} seconds")
    print("\nGemini Response:")
    print(response.text)

except Exception as e:
    print("\nAPI ERROR:")
    print(type(e).__name__, str(e))
