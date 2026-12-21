import os
from fastapi import FastAPI
from pydantic  import BaseModel
from google import genai
app = FastAPI()
client = genai.Client(
    api_key=os.environ.get("GEMINI_API_KEY")
)
MODEL = "gemini-3.5-flash-lite"
class question(BaseModel):
    question:str
@app.get("/")
def home():
    return {"message": "LLM API is running!"}
@app.post("/ask")
async def ask(data:question):
    response = await client.aio.models.generate_content(
        model= MODEL,
        contents=data.question
    )
    return {
        "question": data.question,
        "answer": response.text
    }