"""
LangChain is an open-source Python framework used to build LLM-powered 
applications.

LangChain provides reusable components that make these pipelines easier to build and maintain.
"""
import os
from langchain_google_genai import ChatGoogleGenerativeAI
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY is missing")
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key = api_key,
    temperature = 0
)
question = input("Enter the Question:")
response = llm.invoke(question)
print("\n Answer:",response.content)