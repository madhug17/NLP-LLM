import os
from google import genai
from google.genai import types
from google.genai.errors import ClientError

API_KEY = os.environ["GEMINI_API_KEY"]

client = genai.Client(
    api_key=API_KEY,
    http_options=types.HttpOptions(
        api_version="v1beta"
    )
)

MODEL = "gemini-3.8-flash"

# Read Ramayana document
with open(
    "../week-5/paragraph_chunks.txt",
    "r",
    encoding="utf-8"
) as file:
    document = file.read()

cache = None

# Try explicit context caching
try:
    print("Creating context cache...")

    cache = client.caches.create(
        model=MODEL,
        config=types.CreateCachedContentConfig(
            display_name="ramayana_cache",
            contents=[document],
            ttl="300s"
        )
    )

    print("Context cache created!")

except ClientError as e:
    if e.code == 429:
        print("Cache quota unavailable.")
        print("Using local context fallback.")
    else:
        raise

# Chat loop
try:
    while True:

        question = input("\nYou: ")

        if question.lower() == "exit":
            break

        try:
            if cache:
                response = client.models.generate_content(
                    model=MODEL,
                    contents=question,
                    config=types.GenerateContentConfig(
                        cached_content=cache.name
                    )
                )

            else:
                prompt = f"""
                Answer using the following document.

                Document:
                {document}

                Question:
                {question}
                """

                response = client.models.generate_content(
                    model=MODEL,
                    contents=prompt
                )

            print("\nAI:", response.text)

        except ClientError as e:
            print("Generation failed:", e)

finally:
    if cache:
        client.caches.delete(name=cache.name)
        print("Cache deleted.")