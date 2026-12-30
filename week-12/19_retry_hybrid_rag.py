"""
User Question
      ↓
Celery Job Queue
      ↓
Redis Cache
      ↓
   Cache Hit?
   /        \
 YES         NO
  ↓           ↓
Return    Local / Gemini
              ↓
          API Failure?
          /        \
         NO        YES
          ↓         ↓
       Success    Retry
                    ↓
              Maximum 3 Retries
"""
from celery import Celery
from importlib import import_module 
from google.genai import types,errors
hybrid = import_module("15_redis_hybrid_agent")
app = Celery(
    "retry_hybrid_rag",
    broker="redis://localhost:6379/0",
    backend="redis://localhost:6379/1"
)
@app.task(name="hybrid_rag",bind=True,max_retries=3)
def hybrid_rag(self,question,model):# background task man 
    try:
        print(f"Processing: {question}")
        answer =hybrid.redis_agent(question,model) # our local gemini and LLM is working inside the celery 
        return answer
    except errors.APIError as e:
        if e.code in (429, 500, 502, 503, 504):
           print(
                f"Retrying... Attempt "
                f"{self.request.retries + 1}"
            )
           raise self.retry(
               exc =e,
               countdown=5
           ) 
        raise
if __name__ == "__main__":
        question = input("Enter question: ").strip()
        model = input(
        "Select model (local/gemini): "
    ).strip().lower()
        if model not in ["local", "gemini"]:
            print("Invalid model.")
        else:
             
            task = hybrid_rag.delay(question,model)
            print("Job ID:", task.id)
            print("Task Status:", task.status)