import os
import json
import time
from google import genai
from google.genai import types, errors

API_KEY = os.environ.get("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("Key not found....")

client = genai.Client(api_key=API_KEY)

MODEL = "gemini-3.8-flash"
CACHE_FILE = "response_cache.json"

# Step 1: Load cache

if os.path.exists(CACHE_FILE):
    with open(CACHE_FILE, "r", encoding="utf-8") as f:
        cache = json.load(f)
else:
    cache = {}

# Step 2: Define schema

response_schema = {
    "type": "OBJECT",
    "properties": {
        "topic": {"type": "STRING"},
        "answer": {"type": "STRING"}
    },
    "required": ["topic", "answer"]
}

# Step 3: Save cache

def save_cache():
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=4)


# Step 4: Response caching + retry mechanism

def get_response(question):

    key = question.strip().lower()

    # Cache Hit
    if key in cache:
        print("\nCache Hit! No API call needed.")
        return cache[key]

    print("\nCache Miss! Calling Gemini...", flush=True)

    max_retries = 4
    delay = 2

    for attempt in range(max_retries):

        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=question,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=response_schema
                )
            )

            data = json.loads(response.text)

            cache[key] = data
            save_cache()

            return data

        except errors.APIError as e:

            if e.code not in (429, 500, 503, 504):
                raise

            if attempt == max_retries - 1:
                raise

            print(
                f"Error {e.code}. Retrying in {delay} seconds...",
                flush=True
            )

            time.sleep(delay)
            delay *= 2


# Step 5: Chatbot loop

print("Cached AI Chatbot Started!")
print("Type 'exit' to stop.\n")

while True:

    question = input("You: ")

    if question.strip().lower() == "exit":
        break

    try:
        start = time.perf_counter()

        data = get_response(question)

        print("\nAI Response:")
        print(json.dumps(data, indent=4))

        print(
            "\nResponse Time:",
            round(time.perf_counter() - start, 3),
            "seconds\n"
        )

    except Exception as e:
        print("Error:", type(e).__name__, str(e))