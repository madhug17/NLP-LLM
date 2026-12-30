
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from celery.result import AsyncResult
import importlib

# ==========================================
# 1. IMPORT CELERY TASK
# ==========================================

background_module = importlib.import_module("20_background_rag")

background_rag = background_module.background_rag
celery_app = background_module.app

# ==========================================
# 2. FASTAPI APP
# ==========================================

app = FastAPI(
    title="Background RAG API",
    description="Asynchronous Multi-Document RAG API",
    version="1.0"
)

# ==========================================
# 3. REQUEST MODEL
# ==========================================

class QuestionRequest(BaseModel):
    question: str

# ==========================================
# 4. HOME ENDPOINT
# ==========================================

@app.get("/")
def home():
    return {
        "message": "Background RAG API is running"
    }

# ==========================================
# 5. SUBMIT QUESTION
# ==========================================

@app.post("/ask")
def ask_question(request: QuestionRequest):

    if not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )

    task = background_rag.delay(request.question)

    return {
        "message": "Question submitted successfully",
        "job_id": task.id,
        "status": "PROCESSING"
    }

# ==========================================
# 6. CHECK TASK STATUS
# ==========================================

@app.get("/status/{job_id}")
def check_status(job_id: str):

    task = AsyncResult(
        job_id,
        app=celery_app
    )

    response = {
        "job_id": job_id,
        "status": task.status
    }

    if task.status == "SUCCESS":
        response["result"] = task.result

    elif task.status == "FAILURE":
        response["error"] = str(task.result)

    return response

# ==========================================
# 7. GET COMPLETED RESULT
# ==========================================

@app.get("/result/{job_id}")
def get_result(job_id: str):

    task = AsyncResult(
        job_id,
        app=celery_app
    )

    if task.status == "PENDING":
        return {
            "job_id": job_id,
            "status": "PENDING",
            "message": "Task is waiting or job ID is unknown"
        }

    if task.status in ["STARTED", "RETRY"]:
        return {
            "job_id": job_id,
            "status": task.status,
            "message": "Task is still processing"
        }

    if task.status == "FAILURE":
        raise HTTPException(
            status_code=500,
            detail=str(task.result)
        )

    if task.status == "SUCCESS":
        return {
            "job_id": job_id,
            "status": "SUCCESS",
            "result": task.result
        }

    return {
        "job_id": job_id,
        "status": task.status
    }
