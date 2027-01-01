import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import JsonOutputParser

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.getenv("GEMINI_API_KEY"),
)

parser = JsonOutputParser()
question = input("Enter the question: ")

prompt = f"""
Give information about {question} in JSON format.

Return these keys:
- name
- father
- kingdom

{parser.get_format_instructions()}
"""

response = model.invoke(prompt) # Generates the answer
answer = parser.invoke(response) # Converts the answer into a dictionary

print("\nAnswer:", answer)
print("\nName:", answer.get("name"))
print("Father:", answer.get("father"))
print("Kingdom:", answer.get("kingdom"))

print("\nToken Usage:")
print(response.usage_metadata)
