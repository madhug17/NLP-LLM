"""
User / Postman / Frontend
          ↓
       FastAPI
          ↓
Multi-Document Intelligence Agent
          ↓
Question Classification
          ↓
Document Routing
          ↓
Hybrid Retrieval (BM25 + Vector)
          ↓
Cross-Encoder Reranking
          ↓
Gemini Answer Generation
          ↓
Hallucination Verification
          ↓
JSON Response + Sources
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from pathlib import Path
import importlib.util
BASE_DIR = Path(__file__).resolve().parent
AGENT_PATH = BASE_DIR / "17_final_multi_document_agent.py"
def load_module(name, path):
    spec = importlib.util.spec_from_file_location(
        name, path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
print("Loading multi-document agent...")

agent = load_module(
    "multi_document_agent",
    AGENT_PATH
)
app = FastAPI(
    title="Multi-Document Intelligence API",
    description="Week 11 Multi-Document RAG Agent",
    version="1.0.0"
)
class QuestionRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=2000
    )
@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "agent": "Multi-Document Intelligence Agent"
    }
@app.post("/ask")
def ask_question(request: QuestionRequest):
    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )

    try:
        # Execute the existing agent
        result = agent.run_agent(question)

        # Return structured JSON
        return result

    except Exception as e:
        raise HTTPException(
            status_code=503,
            detail=str(e)
        )
# --------------------------------------------------
# Answer Endpoint (GET)
# --------------------------------------------------

@app.get("/answer")
def get_answer(question: str):
    question = question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )

    try:
        result = agent.run_agent(question)

        return result

    except Exception as e:
        raise HTTPException(
            status_code=503,
            detail=str(e)
        )