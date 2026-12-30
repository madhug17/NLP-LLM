"""
User Question
      ↓
Check Redis
      ↓
  Cache Hit?
   /      \
 YES       NO
  ↓         ↓
Return    Existing Hybrid Agent
Answer          ↓
          Local LLM / Gemini
                ↓
          Store in Redis
                ↓
          Return Answer
"""
import redis
import time
import os
import sys
from pathlib import Path
from google import genai
import chromadb
import importlib.util
client = redis.Redis(
    host="localhost",
    port=6379,
    decode_responses=True
)
BASE_DIR = Path(__file__).resolve().parent
WEEK8_DIR = BASE_DIR.parent / "week-8"
sys.path.insert(0, str(WEEK8_DIR))
spec = importlib.util.spec_from_file_location(
    "local",
    WEEK8_DIR / "01_local_ramayana.py"
)
local = importlib.util.module_from_spec(spec)
spec.loader.exec_module(local)
gemini = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"]
)
def generate_answer(question,model):
    if model == "local":
        return local.generate_text(
            question,
            max_new_tokens=30
        )
    else:
        response = gemini.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=question
        )
        return response.text
def redis_agent(question,model):
    start = time.perf_counter()
    key = f"qa_v2:{model}:{question.strip().lower()}"
    answer = client.get(key)
    if answer is not None:
        print("\n[Redis Cache HIT]")
    else:
        print("\n[Redis Cache MISS]")
        answer = generate_answer(question,model)
        client.setex(key,3600,answer)
    print("\nAnswer:", answer)
    print(
        "Response Time:",
        round(time.perf_counter() - start, 4),
        "seconds"
    )
    return answer
if __name__ == "__main__":
    print("Redis Hybrid Agent Started")
    while True:
        question = input("\nEnter question: ").strip()
        if question.lower() in ["exit","cls"]:
            break
        if not question:
            continue
        model = input(
            "Select model (local/gemini): "
        ).strip().lower()
        if model not in ["local", "gemini"]:
            print("Invalid model.")
            continue
        redis_agent(question, model)