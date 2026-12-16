import torch
from datasets import load_from_disk
from transformers import (AutoTokenizer , AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding
)
from trl.experimental.ppo import PPOTrainer, PPOConfig
Device = "CPU"
tokenizer = AutoTokenizer.from_pretrained("./sft_model")
actor = AutoModelForCausalLM.from_pretrained(
     "./sft_model"
)
actor.config.use_cache = False
reference = AutoModelForCausalLM.from_pretrained(
    "./sft_model"
)
reference.eval()
for param in reference.parameters():
    param.requires_grad = False
reward_model = AutoModelForSequenceClassification.from_pretrained(
    "./reward_model"
)
reward_model.eval()

for param in reward_model.parameters():
    param.requires_grad = False
print("\nLoading critic...")
value_model = AutoModelForSequenceClassification.from_pretrained(
    "./value_model"
)
# PPO needs hidden states from the critic backbone
value_model.config.output_hidden_states = True
value_model.config.use_cache = False
value_model.train()
print("\nLoading PPO dataset...")
dataset = load_from_disk("./ppo_dataset")
print("Dataset size:", len(dataset))
print("Dataset columns:", dataset.column_names)
ppo_config = PPOConfig(
    output_dir="./ppo_output",
    per_device_train_batch_size=2,
    total_episodes=4,
    num_ppo_epochs=1,
    num_mini_batches=1,
    response_length=12,
    local_rollout_forward_batch_size=1,
    learning_rate=1e-6,
    kl_coef=0.05,
    cliprange=0.2,
    vf_coef=0.1,
    temperature=0.7,
    stop_token="eos",
    use_cpu=True,
    optim="adamw_torch",
    gradient_checkpointing=False,
    use_cache=False,
    logging_steps=1,
    report_to="none",
    save_strategy="no",
    num_sample_generations=0
)
trainer = PPOTrainer(
    args=ppo_config,
    processing_class=tokenizer,
    model=actor,
    ref_model=reference,
    reward_model=reward_model,
    train_dataset=dataset,
    value_model=value_model,
    data_collator=DataCollatorWithPadding(
        tokenizer=tokenizer
    )
)
print("\nAll four models connected successfully!")
print("\nStarting PPO training...")
trainer.train()
print("\nPPO training completed!")
trainer.save_model("./ppo_actor")
tokenizer.save_pretrained("./ppo_actor")

print("\nTrained actor saved to ./ppo_actor")

# Save updated critic separately
value_model.save_pretrained("./ppo_value_model")

print("Trained critic saved to ./ppo_value_model")

