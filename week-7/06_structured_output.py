from google import genai
from google.genai import types,errors
import os
import json
import time

API_KEY = os.environ.get("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("Key not found...")

client = genai.Client(
    api_key=API_KEY,
    http_options=types.HttpOptions(timeout=120000)
)
response_schema = {
    "type": "OBJECT",
    "properties": {
        "name": {"type": "STRING"},
        "avatar": {"type": "STRING"},
        "father": {"type": "STRING"},
        "wife": {"type": "STRING"},
        "kingdom": {"type": "STRING"}
    },
    "required": [
        "name",
        "avatar",
        "father",
        "wife",
        "kingdom"
    ]
}

prompt = "Give information about Lord Rama."

for attempt in range(5):
    try:
        response = client.models.generate_content(
            model="gemini-3.8-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=response_schema
            )
        )

        data = json.loads(response.text)

        print("\nGemini JSON Response:")
        print(json.dumps(data, indent=4))

        print("\nName:", data["name"])
        print("Father:", data["father"])
        print("Wife:", data["wife"])

        break

    except errors.ServerError as e:
        if e.code != 503:
            raise

        if attempt == 4:
            print("Server unavailable. Try again later.")
            break

        wait_time = 2 ** attempt

        print(f"Server busy. Retrying in {wait_time}s...")
        time.sleep(wait_time)

    except Exception as e:
        print("Error:", type(e).__name__, str(e))
        break