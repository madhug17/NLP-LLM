import time
from google import genai
from google.genai import types
import os
import json
API_KEY = os.environ.get("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("Key not found...")
client = genai.Client(
    api_key=API_KEY,
    http_options=types.HttpOptions(timeout=18000)
)
MODEL ="gemini-3.8-flash"
schemas = {
    "character": {
        "type": "OBJECT",
        "properties": {
            "name": {"type": "STRING"},
            "father": {"type": "STRING"},
            "wife": {"type": "STRING"},
            "kingdom": {"type": "STRING"}
        }
    },

    "programming": {
        "type": "OBJECT",
        "properties": {
            "name": {"type": "STRING"},
            "definition": {"type": "STRING"},
            "features": {
                "type": "ARRAY",
                "items": {"type": "STRING"}
            },
            "example": {"type": "STRING"}
        }
    },

    "city": {
        "type": "OBJECT",
        "properties": {
            "name": {"type": "STRING"},
            "state": {"type": "STRING"},
            "country": {"type": "STRING"},
            "landmarks": {
                "type": "ARRAY",
                "items": {"type": "STRING"}
            }
        }
    },

    "general": {
        "type": "OBJECT",
        "properties": {
            "topic": {"type": "STRING"},
            "answer": {"type": "STRING"}
        }
    }
}
question = input("Enter the question ")
try:
    classification = client.models.generate_content(
        model= MODEL,
        contents=f"""
        Classify the following question into one category.

        Categories:
        character
        programming
        city
        general

        Return only the category name.

        Question: {question}
        """
    )
    category = classification.text.strip().lower() #First API call
    print("\nDetected Category:", category)
    selected_schema = schemas.get(
        category, schemas["general"]
    )
    response = client.models.generate_content(
        model = MODEL,
        contents = question,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=selected_schema
        )
    )
    data = json.loads(response.text)
    print("\nDynamic JSON Response:")
    print(json.dumps(data,indent=4))
except Exception as e:
    print("Error:", type(e).__name__, str(e))