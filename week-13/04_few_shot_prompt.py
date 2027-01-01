import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import FewShotPromptTemplate,PromptTemplate
llm = ChatGoogleGenerativeAI(
    api_key = os.getenv("GEMINI_API_KEY"),
    model = "gemini-3.5-flash-lite",
    temperature = 0
)
examples = [
    {
        "question": "Who is Rama?",
        "answer": "Rama is the prince of Ayodhya."
    },
    {
        "question": "Who is Sita?",
        "answer": "Sita is the wife of Rama."
    },
    {
        "question": "Who is Hanuman?",
        "answer": "Hanuman is a devoted follower of Rama."
    }
]
example_template = PromptTemplate.from_template(
    "Question: {question}\nAnswer: {answer}"
)
template = FewShotPromptTemplate(
    examples = examples,
    example_prompt=example_template,
    prefix = "Answer questions about the Ramayana in one sentence.",
    suffix = "Question: {question}\nAnswer:",
    input_variables=["question"]
)
question = input("Enter question: ")
prompt = template.invoke({"question": question})
print("\nGenerated Prompt:")
print(prompt.to_string())
response = llm.invoke(prompt)

print("\nAnswer:", response.text())