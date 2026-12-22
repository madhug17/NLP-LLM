import os
import time
import sys
import importlib.util

from pathlib import Path
from google import genai
from google.genai import errors

from sentence_transformers import SentenceTransformer, util


# -----------------------------
# Gemini Configuration
# -----------------------------

client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"]
)

MODEL_NAME = "gemini-3.5-flash-lite"

chat = client.chats.create(model=MODEL_NAME)


# -----------------------------
# Load Local LLM
# -----------------------------

BASE_DIR = Path(__file__).resolve().parent

WEEK8_DIR = BASE_DIR.parent / "week-8"

LOCAL_MODEL_PATH = WEEK8_DIR / "01_local_ramayana.py"

sys.path.insert(0, str(WEEK8_DIR))

spec = importlib.util.spec_from_file_location(
    "local_ramayana",
    LOCAL_MODEL_PATH
)

local_model = importlib.util.module_from_spec(spec)

spec.loader.exec_module(local_model)


# -----------------------------
# Load Semantic Quality Model
# -----------------------------

print("\nLoading Semantic Quality Model...")

quality_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

print("Semantic Quality Model loaded!")

SIMILARITY_THRESHOLD = 0.35


# -----------------------------
# Answer Quality Checker
# -----------------------------

def check_answer(question, answer):

    if not isinstance(answer, str):
        return False

    answer = answer.strip()

    if len(answer) < 3:
        return False

    invalid_answers = [
        "i don't know",
        "i do not know",
        "unknown",
        "no answer",
        "error"
    ]

    for invalid in invalid_answers:

        if invalid in answer.lower():
            return False

    # Convert question and answer into embeddings

    embeddings = quality_model.encode(
        [question, answer],
        convert_to_tensor=True
    )

    # Calculate cosine similarity

    similarity = util.cos_sim(
        embeddings[0],
        embeddings[1]
    ).item()

    print(f"Semantic Similarity: {similarity:.4f}")

    print(f"Required Threshold: {SIMILARITY_THRESHOLD}")

    return similarity >= SIMILARITY_THRESHOLD


# -----------------------------
# Local LLM Generation
# -----------------------------

def local_generate(question):

    return local_model.generate_text(question)


# -----------------------------
# Gemini Generation
# -----------------------------

def gemini_generate(question):

    print("\nSwitching to Gemini...")

    response = chat.send_message(question)

    return response.text


# -----------------------------
# Resilient Agent
# -----------------------------

def generate_answer(question):

    max_local_attempts = 2

    for attempt in range(1, max_local_attempts + 1):

        try:

            print(
                f"\nLocal LLM: Attempt "
                f"{attempt}/{max_local_attempts}"
            )

            answer = local_generate(question)

            print("\nLocal Generated Answer:", answer)

            print("\nChecking answer quality...")

            if check_answer(question, answer):

                print("Quality Check: Passed")

                return answer, "Local LLM"

            print("Quality Check: Failed")

        except Exception as e:

            print("Local Model Error:", e)

        if attempt < max_local_attempts:

            print("\nRetrying Local LLM...")


    # Both local attempts failed

    print("\nLocal model failed twice.")

    answer = gemini_generate(question)

    return answer, "Gemini"


# -----------------------------
# Main Chat Loop
# -----------------------------

while True:

    question = input("\nYou: ")

    if question.lower() == "exit":
        break

    start_time = time.perf_counter()

    try:

        answer, model_used = generate_answer(question)

        print(f"\nModel Used: {model_used}")

        print("\nAgent:", answer)

    except errors.APIError as e:

        print("Gemini API Error:", e)

    except Exception as e:

        print("Agent Error:", e)

    finally:

        elapsed = time.perf_counter() - start_time

        print(f"\nExecution Time: {elapsed:.2f}s")