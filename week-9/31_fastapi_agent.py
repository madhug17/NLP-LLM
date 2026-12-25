import importlib.util
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent


# ==========================================
# 1. Load Final Memory Agent
# ==========================================

spec = importlib.util.spec_from_file_location(
    "memory_agent",
    BASE_DIR / "30_final_memory_agent.py"
)

memory_agent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(memory_agent)


# ==========================================
# 2. Create FastAPI Application
# ==========================================

app = FastAPI(
    title="Ramayana Hybrid Memory Agent",
    description="Local LLM + Gemini + RAG + Long-Term Memory",
    version="1.0.0"
)


# ==========================================
# 3. Request Schema
# ==========================================

class QuestionRequest(BaseModel):

    question: str = Field(
        ...,
        min_length=1,
        examples=["Who is Rama's father?"]
    )


# ==========================================
# 4. Home Endpoint
# ==========================================

@app.get("/")
def home():

    return {
        "message": "Hybrid Memory Agent API is running",
        "status": "active"
    }


# ==========================================
# 5. Health Check
# ==========================================

@app.get("/health")
def health():

    return {
        "status": "healthy"
    }


# ==========================================
# 6. Ask Agent Endpoint
# ==========================================

@app.post("/ask")
def ask_agent(request: QuestionRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    try:

        result = memory_agent.final_memory_agent(
            question
        )

        return result

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )