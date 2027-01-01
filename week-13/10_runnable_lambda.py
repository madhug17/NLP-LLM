from langchain_core.runnables import RunnableLambda
def uppercase_text(text):
    return text.upper()
chain = RunnableLambda(uppercase_text)
results = chain.invoke("hello rama")
print(results)