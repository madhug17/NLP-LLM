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
tool_name = "multiply"
arguments = {
    "a": 25,
    "b": 4
}
result = tools[tool_name](**arguments)
print("Selected tool:", tool_name)
print("Arguments:", arguments)
print("Result:", result)