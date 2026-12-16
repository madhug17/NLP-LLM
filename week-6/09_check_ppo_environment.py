
import os
import torch
import transformers
import peft

print("=" * 50)
print("PPO ENVIRONMENT CHECK")
print("=" * 50)

print("Python / PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("Transformers:", transformers.__version__)
print("PEFT:", peft.__version__)

try:
    import trl
    print("TRL:", trl.__version__)
except ImportError:
    print("TRL: NOT INSTALLED")

print("\nMODEL FOLDERS")
for folder in ["sft_model", "reward_model"]:
    print(f"{folder}: {os.path.exists(folder)}")

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("Running on CPU")
