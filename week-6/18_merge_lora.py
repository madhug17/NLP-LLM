
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel, PeftConfig

ADAPTER_PATH = "./lora_adapter" # already exiting weights 
OUTPUT_PATH = "./merged_lora_model" # teaching the weights to this output
print("Reading LoRA adapter configuration...")

# Automatically identify the base model used during LoRA training
peft_config = PeftConfig.from_pretrained(ADAPTER_PATH)
BASE_MODEL = peft_config.base_model_name_or_path

print("Base model:", BASE_MODEL)

# Load original base model
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL
)

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

# Attach trained LoRA adapter
print("Loading LoRA adapter...")

model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_PATH
)

print("Adapter loaded successfully!")
# Merge LoRA weights into base model
print("Merging weights...")
merged_model = model.merge_and_unload()
# Save complete merged model
merged_model.save_pretrained(OUTPUT_PATH)
tokenizer.save_pretrained(OUTPUT_PATH)
print("================================")
print("LoRA merging completed!")
print("Saved at:", OUTPUT_PATH)
print("================================")
