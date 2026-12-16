
import inspect
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification
)

from trl.experimental.ppo import PPOConfig, PPOTrainer

DEVICE = "cpu"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained("./sft_model")

print("\nLoading actor...")
actor = AutoModelForCausalLM.from_pretrained(
    "./sft_model"
).to(DEVICE)

print("\nLoading reward model...")
reward_model = AutoModelForSequenceClassification.from_pretrained(
    "./reward_model"
).to(DEVICE)

actor.eval()
reward_model.eval()

prompt = "Explain RAG in simple words."

inputs = tokenizer(
    prompt,
    return_tensors="pt"
).to(DEVICE)

with torch.no_grad():
    actor_output = actor(**inputs)
    reward_output = reward_model(**inputs)

print("\n========== MODEL OUTPUT CHECK ==========")
print("Actor logits shape:", actor_output.logits.shape)
print("Reward logits shape:", reward_output.logits.shape)
print("Reward score:", reward_output.logits.item())

print("\n========== PPO API ==========")
print("PPOConfig:", inspect.signature(PPOConfig))
print("PPOTrainer:", inspect.signature(PPOTrainer))
