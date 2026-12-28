"""
User question
      ↓
Retrieve relevant chunks
      ↓
Local Mini-GPT attempts extraction
      ↓
Validate JSON and extracted facts
      ↓
Valid? ── Yes → Return local result
      │
      No
      ↓
Gemini fallback
"""
import os
import json
from pathlib import Path
from sentence_transformers import SentenceTransformer
from google import genai
from google.genai import types,errors
import importlib.util
import chromadb
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR/"chroma_db"
MODEL_NAME = "gemini-3.5-flash-lite"
def load_model(name,file):
    spec = importlib.util.spec_from_file_location(
        name,file
    )
    module = importlib.util.module_from_spec(
        spec
    )
    spec.loader.exec_module(
        module
    )
    return module
client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"]
)
client_db = chromadb.PersistentClient(
    path=str(DB_PATH)
)
collection = client_db.get_collection(
    name = "multi_document_chunks"
)
model = SentenceTransformer(
    "all-MiniLM-L6-v2",
    device="cpu"
)
def retrieve_model(question):
    result = model.encode(
        question,
        convert_to_numpy=True
    )
    response = collection.query(
        query_embeddings=[result],
        n_results=5,
        include=[
            "documents",
            "distances",
            "metadatas"
        ]
    )
def gemini_answer(question):
    prompt = f"""
"""
    response = client.models.generate_content(
        model = MODEL_NAME,
        contents=prompt
    )
    json.loads(response.text)
def gemini_summary(question):
    prompt = f"""
"""
    response = client.models.generate_content(
        model = MODEL_NAME,
        contents=prompt
        #config=
    )
def display(question):
    pass 
if __name__ == "__main__":
    while True:
        question = input("enter the question:")
        if question.lower() in ['exit','stop','quit']:
            break


