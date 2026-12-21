import os
import json
from google import genai
from google.genai import types
client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"]
)
MODEL_NAME = "gemini-3.5-flash-lite"
def add(a:int,b:int)-> int:
    return a+b
def subtract(a:int,b:int)->int:
    return a-b
def multiply(a:int,b:int)->int:
    return a*b
def divide(a:int,b:int)->int:
    if b==0:
        return  "Cannot divide by zero"
    return a/b
tools = {
    "add": add,
    "subtract": subtract,
    "multiply": multiply,
    "divide": divide
}
def select_tool(question):
    prompt = f"""
    You are an AI agent.
    Select the correct operation based on
    the user's question.
    Available tools:
    - add
    - subtract
    - multiply
    - divide
    Extract the two numbers as arguments.
    Return JSON in this format:

    {{
        "tool": "multiply",
        "arguments": {{
            "a": 25,
            "b": 4
        }}
    }}

    User question: {question}
    """
    response = client.models.generate_content(
        model= MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json"
        )
    )
    return json.loads(response.text)
def execute_tool(decision):
    tool_name = decision["tool"]
    arguments = decision["arguments"]
    if tool_name not in tools:
        return "Invalid tool"
    print("Selected tool:", tool_name)
    print("Arguments:", arguments)

    result = tools[tool_name](**arguments)
    return result
print("AI Agent Started!")
print("Type 'exit' to stop.")
while True:
    question = input("\nYou:")
    if question.lower() == "exit":
        break
    try:
        decision = select_tool(question)
        print("LLM Decision:", decision)
        result = execute_tool(decision)
        print("Final Result:", result)
    except Exception as e:
        print("Error:", e)