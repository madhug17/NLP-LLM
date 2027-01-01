"""
          Topic: RAG
              |
       ┌──────┴──────┐
       ↓             ↓
  Summarize       Give example
       ↓             ↓
       └──────┬──────┘
              ↓
       One dictionary
"""
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel
model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.getenv("GEMINI_API_KEY")
)
summary_prompt = ChatPromptTemplate.from_template(
    "Summarize {topic} in 2 sentences."
)

example_prompt = ChatPromptTemplate.from_template(
    "Give a simple example of {topic}."
)
summay_chain = summary_prompt | model | StrOutputParser()
example_chain = example_prompt | model | StrOutputParser()
parallel_chain = RunnableParallel(
    summary = summary_prompt,
    example = example_chain
)
topic = input("Enter a topic: ")
answer = parallel_chain.invoke({"topic": topic})
print("\nSummary:", answer["summary"])
print("\nExample:", answer["example"])