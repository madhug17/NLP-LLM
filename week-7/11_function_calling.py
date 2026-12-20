import os
from google import genai
from google.genai import types
from google.genai.errors import ClientError

API_KEY = os.environ.get("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("GEMINI_API_KEY environment variable is not set.")

client = genai.Client(api_key=API_KEY)
MODEL = "gemini-3.5-flash-lite"

def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    print("Executing Python function...")
    return a * b

config = types.GenerateContentConfig(
    tools=[multiply],
    automatic_function_calling=types.AutomaticFunctionCallingConfig(
        disable=True
    )
)

question = "What is 25 multiplied by 4?"

try:
    response = client.models.generate_content(
        model=MODEL,
        contents=question,
        config=config
    )

    if response.function_calls:
        call = response.function_calls[0]
        print("Function name:", call.name)
        print("Arguments:", call.args)

        if call.name == "multiply":
            result = multiply(**call.args)
        else:
            raise ValueError(f"Unknown function: {call.name}")

        print("Function result:", result)

        function_response = types.Part.from_function_response(
            name=call.name,
            response={"result": result}
        )

        contents = [
            types.Content(
                role="user",
                parts=[types.Part(text=question)]
            ),
            response.candidates[0].content,
            types.Content(
                role="user",
                parts=[function_response]
            )
        ]

        final_response = client.models.generate_content(
            model=MODEL,
            contents=contents,
            config=config
        )
        print("AI:", final_response.text)
    else:
        print("AI:", response.text)

except ClientError as e:
    if e.code == 429:
        print("Gemini quota exhausted. Try again later.")
    else:
        raise
