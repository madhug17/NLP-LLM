from fastapi import FastAPI
from pydantic import BaseModel
from importlib import import_module
from uuid import uuid4

router = import_module("03_model_router")
memory = import_module("05_memory_db")

app = FastAPI(
    title="Hybrid AI Assistant",
    version="2.0"
)

memory.initialize_db()


class ChatRequest(BaseModel):
    question: str
    session_id: str | None = None


@app.get("/")
def home():
    return {
        "message": "Hybrid AI Assistant API is running"
    }


@app.post("/chat")
def chat(request: ChatRequest):

    session_id = request.session_id or str(uuid4())

    # Load previous conversations
    history = memory.get_history(session_id)

    # Generate answer
    answer = router.route_question(
        request.question,
        history
    )

    # Save conversation permanently
    memory.save_message(
        session_id,
        request.question,
        answer
    )

    return {
        "session_id": session_id,
        "question": request.question,
        "answer": answer,
        "memory_turns": len(memory.get_history(session_id))
    }


@app.delete("/memory/{session_id}")
def clear_memory(session_id: str):

    memory.delete_history(session_id)

    return {
        "message": "Memory cleared successfully"
    }