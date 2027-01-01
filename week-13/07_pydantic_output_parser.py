import os
from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_core.output_parsers import PydanticOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.getenv("GEMINI_API_KEY"),
)

class Character(BaseModel):
    name: str
    father: str
    mother: str
    kingdom: str

parser = PydanticOutputParser(pydantic_object=Character)
question = input("Enter the character name: ")

prompt = f"""
Give information about {question}.

{parser.get_format_instructions()}
"""

response = model.invoke(prompt)
answer = parser.invoke(response)

print("\nName:", answer.name)
print("Father:", answer.father)
print("Kingdom:", answer.kingdom)
print("Mother:", answer.mother)
print("\nToken usage:", response.usage_metadata)
