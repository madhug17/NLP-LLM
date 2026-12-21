from google import genai
import time
import os
from google.genai import types
client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"]
)
MODEL_KEY = "gemini-3.5-flash-lite"
def add(a:int,b:int)-> float:
    return a+b
def subtract(a:int,b:int)-> float:
    return a-b
def multiply(a:int,b:int)-> float:
    return a*b
def divide(a:int,b:int)-> float:
    if b == 0:
        raise ValueError("Cannot divide by zero")
    return a/b
tools =[add, subtract, multiply, divide]
def run_agent(question):
    responce = client.models.generate_content(
        model=MODEL_KEY,
        contents = question,
        config=types.GenerateContentConfig(
            tools=tools
    )
    )
    return responce.text
print("AI Agent Started!")
print("Type 'exit' to stop.")

while True:

    question = input("\nYou: ")
    if question.lower() == "exit" or "stop":
        break

    try:
        answer = run_agent(question)
        print("Agent:", answer)
    except Exception as e:
        print("Error:", e)