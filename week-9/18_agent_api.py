from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import importlib.util
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "answer_verification_agent",
    BASE_DIR / "19_answer_verification_agent.py"
)
agent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agent)

app = FastAPI(
    title="Ramayana AI Agent",
    description="Answer verification and adaptive retrieval agent",
    version="2.0"
)


class QuestionRequest(BaseModel):
    question: str


class QuestionResponse(BaseModel):
    question: str
    answer: str


@app.get("/")
def home():
    return {
        "message": "Ramayana Verification Agent API is running"
    }


@app.post(
    "/ask",
    response_model=QuestionResponse
)
def ask_agent(request: QuestionRequest):
    question = request.question.strip()
    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )
    try:
        answer = agent.verification_agent(question)
        return {
            "question": question,
            "answer": answer
        }
    except Exception as e:
        print("Agent error:", e)
        raise HTTPException(
            status_code=500,
            detail="Agent execution failed"
        )
