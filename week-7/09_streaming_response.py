import os
import time
from google import genai

API_KEY = os.environ.get("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("Key not found...")

client = genai.Client(api_key=API_KEY)

MODEL = "gemini-3.8-flash"

print("Streaming AI Chatbot Started!")
print("Type 'exit' to stop.\n")

while True:
    question = input("You: ")
    if question.strip().lower() == "exit":
        break
    try:
        start = time.perf_counter()
        first_chunk_time = None
        chunk_count = 0
        print("\nAI: ", end="", flush=True)
        response = client.models.generate_content_stream(
            model=MODEL,
            contents=question
        )
        for chunk in response:
            if chunk.text:
                if first_chunk_time is None:
                    first_chunk_time = time.perf_counter() - start
                chunk_count += 1
                print(
                    f"\n[Chunk {chunk_count} | "
                    f"{time.perf_counter() - start:.2f}s]"
                )
                print(chunk.text, end="", flush=True)
        total_time = time.perf_counter() - start
        print(f"\n\nTotal chunks: {chunk_count}")
        if first_chunk_time is not None:
            print(
                "Time to First Chunk:",
                round(first_chunk_time, 2),
                "seconds"
            )

        print(
            "Total Response Time:",
            round(total_time, 2),
            "seconds\n"
        )

    except Exception as e:
        print("Error:", type(e).__name__, str(e))