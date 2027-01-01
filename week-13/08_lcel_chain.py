import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.getenv("GEMINI_API_KEY")
)
prompt = ChatPromptTemplate.from_template(
    "Explain {topic} in simple words."
)
parser = StrOutputParser()
# LCEL pipeline using |
chain = prompt | model | parser
topic = input("Enter a topic: ")
answer = chain.invoke({"topic": topic})
print("\nAnswer:", answer)