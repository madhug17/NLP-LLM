from celery import Celery
from importlib import import_module
from google.genai import errors
from pathlib import Path
import sys
import os
import json
import redis
BASE_DIR = Path(__file__).resolve().parent
WEEK11_DIR = BASE_DIR.parent/"week-11"
sys.path.insert(0,str(WEEK11_DIR))
rag = import_module("17_final_multi_document_agent")
cache = redis.Redis(
    host="localhost",
    port=6379,
    db=0,
    decode_responses=True
)
app = Celery(
    "background_rag",
    broker="redis://localhost:6379/0",
    backend="redis://localhost:6379/1"
)
@app.task(bind=True,name="background_rag",max_retries=3)
def background_rag(self,question):
    key = f"multi_rag_v1:{question.strip().lower()}"
    cached = cache.get(key)
    if cached is not None:
        print("[Redis Cache HIT]")
        return json.loads(cached)
    print("[Redis Cache MISS]")
    try:
        # 1. Classify and route the question
        category = rag.classify_question(question)
        filenames = rag.route_documents(question)
        subquestions = rag.decompose_question(question, category)
        # 2. Retrieve, rerank and remove duplicate chunks
        all_chunks = {}
        for subquestion in subquestions:
            chunks = rag.hybrid_retrieval(subquestion, filenames)
            chunks = rag.rerank_chunks(subquestion, chunks)

            for chunk in chunks:
                all_chunks[chunk["id"]] = chunk

        final_chunks = list(all_chunks.values())
        if not final_chunks:
            return {
                "answer": "No relevant chunks found.",
                "verified": False,
                "sources": []
            }
        # 3. Generate and verify the answer
        result = rag.generate_answer(
            question, category, final_chunks
        )
        answer = result.get("answer","")
        answerable = result.get("answerable", False)
        supported = False
        if answerable:
            verification = rag.verify_answer(
                question, answer, final_chunks
            )
            supported = verification.get("supported", False)
        sources = []
        if answerable and supported:
            for s in result.get("sources", []):
                if type(s) is int and 1 <= s <= len(final_chunks):
                    metadata = final_chunks[s - 1]["metadata"]
                    sources.append({
                        "filename": metadata.get("filename"),
                        "page": metadata.get("page_number")
                    })
        response = {
            "answer": answer if supported
                      else "Insufficient verified evidence.",
            "verified": supported,
            "sources": sources
        }
        if supported:
            cache.setex(key, 3600, json.dumps(response))

        return response
    except errors.APIError as e:
        if e.code in (429, 500, 502, 503, 504):
            raise self.retry(exc=e, countdown=5)
        raise
if __name__ == "__main__":
    question = input("Enter question: ").strip()

    if question:
        task = background_rag.delay(question)
        print("Job ID:", task.id)
        print("Task Status:", task.status)