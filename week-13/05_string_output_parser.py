import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
model = ChatGoogleGenerativeAI(
    api_key = os.getenv("GEMINI_API_KEY"),
    model = "gemini-3.5-flash-lite",
    temperature = 0
)
parser = StrOutputParser()
question = input("Enter the question:")
response = model.invoke(question)
answer = parser.invoke(response)
print("Answer:", answer)
print("\nToken Usage:")
print(response.usage_metadata)
print("\nResponse Metadata:")
print(response.response_metadata)