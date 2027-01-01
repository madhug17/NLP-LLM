import os
from langchain_google_genai import ChatGoogleGenerativeAI
llm = ChatGoogleGenerativeAI(
    google_api_key = os.getenv("GEMINI_API_KEY"),
    model= "gemini-3.5-flash-lite",
    temperature = 0.7,
    top_p =0.9,
    max_output_tokens = 500
)
question = input("Enter the question:")
response = llm.invoke(question)
print("\n Answer:",response.text)
