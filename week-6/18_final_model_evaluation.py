
import time
import re
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)

# --------------------------------
# CONFIGURATION
# --------------------------------

MODELS = {
    "SFT": "./sft_model",
    "PPO": "./ppo_actor",
    "DPO": "./dpo_model"
}

TEST_CASES = [
    {
        "question": "Who was the father of Rama?",
        "expected": "Dasharatha"
    },
    {
        "question": "Who was the wife of Rama?",
        "expected": "Sita"
    },
    {
        "question": "Who was the younger brother of Rama?",
        "expected": "Lakshmana"
    },
    {
        "question": "Which kingdom did Rama rule?",
        "expected": "Ayodhya"
    }
]

DEVICE = "cpu"

# --------------------------------
# LOAD TOKENIZER
# --------------------------------

tokenizer = AutoTokenizer.from_pretrained("./sft_model")
tokenizer.pad_token = tokenizer.eos_token

# --------------------------------
# EVALUATION FUNCTION
# --------------------------------

def evaluate_model(model_name, model_path):

    print("\n" + "=" * 60)
    print("EVALUATING:", model_name)
    print("=" * 60)

    model = AutoModelForCausalLM.from_pretrained(model_path)
    model.to(DEVICE)
    model.eval()

    correct = 0
    total_time = 0

    for test in TEST_CASES:

        question = test["question"]
        expected = test["expected"]

        prompt = (
            f"### Instruction:\n{question}\n\n"
            f"### Response:\n"
        )

        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=128
        ).to(DEVICE)

        start_time = time.perf_counter()

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=40,
                min_new_tokens=1,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id
            )

        elapsed = time.perf_counter() - start_time
        total_time += elapsed

        new_tokens = outputs[0][
            inputs["input_ids"].shape[1]:
        ]

        answer = tokenizer.decode(
            new_tokens,
            skip_special_tokens=True
        ).strip()

        # Simple keyword-based evaluation
        is_correct = expected.lower() in answer.lower()

        if is_correct:
            correct += 1

        print("\nQuestion:", question)
        print("Expected:", expected)
        print("Generated:", repr(answer))
        print("Correct:", is_correct)
        print("Time:", round(elapsed, 3), "seconds")

    accuracy = (correct / len(TEST_CASES)) * 100
    avg_time = total_time / len(TEST_CASES)

    print("\n--- MODEL RESULTS ---")
    print("Accuracy:", round(accuracy, 2), "%")
    print("Correct answers:", correct, "/", len(TEST_CASES))
    print("Average generation time:", round(avg_time, 3), "seconds")

    del model

    return {
        "model": model_name,
        "accuracy": accuracy,
        "avg_time": avg_time
    }


# --------------------------------
# RUN ALL EVALUATIONS
# --------------------------------

results = []

for name, path in MODELS.items():

    result = evaluate_model(name, path)
    results.append(result)

# --------------------------------
# FINAL COMPARISON
# --------------------------------

print("\n" + "=" * 60)
print("FINAL MODEL COMPARISON")
print("=" * 60)

print(f"{'MODEL':<12}{'ACCURACY':<15}{'AVG TIME'}")

for result in results:

    print(
        f"{result['model']:<12}"
        f"{result['accuracy']:<15.2f}"
        f"{result['avg_time']:.3f}s"
    )

print("\nEvaluation completed!")
