import os
import asyncio
import time
from google import genai
client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)
MODEL = "gemini-3.5-flash-lite"
questions = [
    "What is Artificial Intelligence?",
    "What is Machine Learning?",
    "What is Deep Learning?",
    "What is a Transformer?"
]
async def generate_response(question):
    response = await client.aio.models.generate_content( # meaning for client.aio ,Uses Gemini's asynchronous client.
        model=MODEL,
        contents=question
    )
    return question, response.text
async def main():
    start = time.perf_counter()
    print("Sending parallel requests...\n")
    tasks = [
        generate_response(q)
        for q in questions
    ]
    results = await asyncio.gather(*tasks) # Runs all the requests concurrently and collects their results in the original question order.
    for question, answer in results:
        print("Question:", question)
        print("Answer:", answer)
        print("-" * 50)

    end = time.perf_counter()
    print(f"\nTotal time: {end - start:.2f} seconds")
    
asyncio.run(main())