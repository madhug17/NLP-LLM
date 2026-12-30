import redis
import time
client = redis.Redis(
    host="localhost",
    port=6379,
    decode_responses=True
)
while True:
    question = input("\n Enter question:").strip()
    if question.lower() in ["exit","stop","cls"]:
        break
    key = f"qa:{question.lower()}"
    start = time.time()
    answer = client.get(key)
    if answer is not None:
        print("\nCache HIT!")
        print("Answer:", answer)
    else:
        print("\n Miss")
        # Temporary answer (Gemini integration later)
        answer = f"Generated answer for:{question}"
        # Store answer for 60 seconds
        client.setex(key,60,answer)
        print("Answer:", answer)
        print("Answer stored in Redis.")
    print(f"Response time: {time.time() - start:.4f}s")