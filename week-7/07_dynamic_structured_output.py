import os
import json
import time
from google import genai
from google.genai import types

# Step 1: Get API key
API_KEY = os.environ.get("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("Key not found...")

client = genai.Client(
    api_key=API_KEY,
    http_options=types.HttpOptions(timeout=120000)
)

MODEL = "gemini-3.8-flash"

# Step 2: Define different JSON schemas
schemas = {
    "character": {
        "type": "OBJECT",
        "properties": {
            "name": {"type": "STRING"},
            "father": {"type": "STRING"},
            "wife": {"type": "STRING"},
            "kingdom": {"type": "STRING"}
        },
        "required": ["name", "father", "wife", "kingdom"]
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
        },
        "required": ["name", "definition", "features", "example"]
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
        },
        "required": ["name", "state", "country", "landmarks"]
    },

    "general": {
        "type": "OBJECT",
        "properties": {
            "topic": {"type": "STRING"},
            "answer": {"type": "STRING"}
        },
        "required": ["topic", "answer"]
    }
}

# Step 3: Local question classifier
def classify_question(question):
    question = question.lower()

    if any(word in question for word in
           ["rama", "ram ", "sita", "character", "lord"]):
        return "character"

    elif any(word in question for word in
             ["python", "java", "programming", "coding"]):
        return "programming"

    elif any(word in question for word in
             ["city", "hyderabad", "delhi", "mumbai"]):
        return "city"

    else:
        return "general"


# Step 4: Take user input
question = input("Enter the question: ")

try:
    # Step 5: Classify locally
    category = classify_question(question)

    print("\nDetected Category:", category)

    # Step 6: Select the appropriate schema
    selected_schema = schemas.get(
        category, schemas["general"]
    )

    # Step 7: Generate structured response
    print("\nGenerating JSON response...", flush=True)

    start = time.time()

    response = client.models.generate_content(
        model=MODEL,
        contents=question,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=selected_schema
        )
    )

    # Step 8: Convert JSON into Python dictionary
    data = json.loads(response.text)

    print("\nDynamic JSON Response:")
    print(json.dumps(data, indent=4))

    print("\nResponse Time:",
          round(time.time() - start, 2), "seconds")

except Exception as e:
    print("Error:", type(e).__name__, str(e))