from google import genai
from google.genai import types
import os
import time

API_KEY = os.environ.get("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("Key not found")

client = genai.Client(
    api_key=API_KEY,
    http_options=types.HttpOptions(timeout=120000)
)

try:
    print("Testing Gemini API...")
    start = time.time()

    response = client.models.generate_content(
        model="gemini-3.8-flash",
        contents="Reply with exactly: API WORKING"
    )

    print("Response:", response.text)
    print("Time:", round(time.time() - start, 2), "seconds")

except Exception as e:
    print("Error:", type(e).__name__, str(e))