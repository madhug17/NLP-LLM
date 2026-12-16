import torch
from datasets import load_from_disk
from trl import DPOConfig, DPOTrainer
from transformers import AutoTokenizer, AutoModelForCausalLM

tokenizer = AutoTokenizer.from_pretrained("./sft_model")
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

policy_model = AutoModelForCausalLM.from_pretrained("./sft_model")
policy_model.config.pad_token_id = tokenizer.pad_token_id
policy_model.config.use_cache = False

reference_model = AutoModelForCausalLM.from_pretrained("./sft_model")
reference_model.config.pad_token_id = tokenizer.pad_token_id
reference_model.eval()
for param in reference_model.parameters():
    param.requires_grad = False

print("\nLoading preference dataset...")
dataset = load_from_disk("./dpo_dataset")
print("Dataset size:", len(dataset))
print("Columns:", dataset.column_names)

print("\nPreparing DPO configuration...")
dpo_config = DPOConfig(
    output_dir="./dpo_output",
    beta=0.1,
    loss_type="sigmoid",
    per_device_train_batch_size=2,
    gradient_accumulation_steps=1,
    num_train_epochs=3,
    learning_rate=5e-6,
    max_length=128,
    precompute_ref_log_probs=True,
    logging_steps=1,
    save_strategy="no",
    report_to="none",
    optim="adamw_torch",
    use_cpu=True,
    gradient_checkpointing=False,
    remove_unused_columns=False
)

trainer = DPOTrainer(
    model=policy_model,
    ref_model=reference_model,
    args=dpo_config,
    train_dataset=dataset,
    processing_class=tokenizer
)

print("\nPolicy and reference models connected!")
print("Starting DPO training...")
trainer.train()

print("\nDPO training completed!")
trainer.save_model("./dpo_model")
tokenizer.save_pretrained("./dpo_model")
print("\nDPO model saved to ./dpo_model")
